"""Per-effect feature rows.

Each `Effect` becomes one factored row — Effect kind OHE + target features + typed
param channels + magnitudes on shared physical scales — embedded model-side by
one shared MLP and added into its owning Entity's token, scaled by 1/sqrt(the
owner's count of Effect rows). A pending halt's Effect row has no owning token:
it is global context.

Two rules the layout depends on:

- **Referents contribute identity, never Effects.** `CardAdd{Bite}` writes a
  name-vocabulary column, not Bite's own encoding. That makes the row depth-0 by
  construction, which matters because the engine's Effect-reference graph
  contains a self-loop (Endless Agony adds itself).
- **Normalization is scoped** — see `_normalize_effect_row`.
"""

from collections.abc import Callable
from collections.abc import Iterable
from collections.abc import Iterator
from enum import StrEnum
from enum import auto
from types import UnionType
from typing import Any, Protocol, SupportsInt, get_args

import numpy as np
import slai
from slai import MAX_SIZE_CARD_PILE_HAND
from slai import Amount
from slai import AmountAbsolute
from slai import AmountRange
from slai import AmountRelative
from slai import CandidateFilter
from slai import CandidatePool
from slai import CardColor
from slai import CardKind
from slai import CardPile
from slai import CardRarity
from slai import CostScope
from slai import DeltaSign
from slai import Effect
from slai import EffectKind
from slai import EffectTemplate
from slai import ModifierKind
from slai import ReadAt
from slai import RelicExclusion
from slai import RelicTier
from slai import RewardRollTrigger
from slai import Rounding
from slai import SelectionKind
from slai import TargetRule
from slai import get_card_templates
from slai import get_event_option_templates
from slai import get_monster_templates
from slai import get_potion_templates
from slai import get_relic_templates

from src.rl.constants import ASCENSION_LEVEL
from src.rl.constants import MAX_SCALED
from src.rl.constants import SCALE_GOLD
from src.rl.constants import SCALE_HEALTH
from src.rl.encoding.layout import make_channel_allocator
from src.rl.encoding.scalars import encode_piecewise_into
from src.rl.encoding.scalars import get_piecewise_dim
from src.rl.types import EffectSource


__all__ = [
    "ENCODING_DIM_EFFECT",
    "ENCODING_DIM_EFFECT_SPARSE",
    "catalog_effect_templates",
    "get_target_rule",
    "make_effect_row",
]

_ASCENSIONS = range(ASCENSION_LEVEL + 1)

# Live Card / Relic amounts arrive Modifier-scaled; catalog maximum is floor rather than a ceiling
_LIVE_SCALE_HEADROOM = 1.5


def catalog_effect_templates() -> Iterator[EffectTemplate]:
    """Yield every Effect template reachable from a static definition, at every ascension.

    Yields
    ------
    EffectTemplate
        One Effect template of a Card, Potion or Relic template, or of an Event Option or a
        Monster move at an ascension from 0 to ASCENSION_LEVEL.
    """

    # Cards
    for template in get_card_templates():
        yield from (
            *template.effect_templates_play,
            *template.effect_templates_discard,
            *template.effect_templates_draw,
        )

    # Potions
    for potion in get_potion_templates():
        yield from potion.effect_templates

    # Relics, one sweep per trigger field
    for relic in get_relic_templates():
        for effect_templates in (
            relic.effect_templates_combat_start,
            relic.effect_templates_turn_start,
            relic.effect_templates_turn_end,
            relic.effect_templates_combat_end,
            relic.effect_templates_pickup,
            relic.effect_templates_rest,
            relic.effect_templates_counter,
        ):
            yield from effect_templates

    # Event Options
    for ascension in _ASCENSIONS:
        for option in get_event_option_templates(ascension):
            yield from option.effect_templates

    # Monster moves
    for ascension in _ASCENSIONS:
        for monster in get_monster_templates(ascension):
            for moveset in monster.movesets:
                for move in moveset:
                    yield from move.effect_templates


# Bucketed by exact type once
_BY_TYPE: dict = {}
for _effect_template in catalog_effect_templates():
    _effect_kind = _effect_template.effect_kind
    _BY_TYPE.setdefault(type(_effect_kind), []).append(_effect_kind)
del _effect_template, _effect_kind


def _amount_parts(amount: Amount) -> tuple[float, float, bool]:
    """Split an Amount union into (absolute, relative_fraction, is_range).

    A range folds to its midpoint in the absolute channel.

    Parameters
    ----------
    amount : Amount
        The amount to split.

    Returns
    -------
    absolute : float
        An absolute amount, or a range's midpoint; 0.0 for a relative one.
    relative_fraction : float
        A relative amount's numerator / denominator; 0.0 otherwise.
    is_range : bool
        Whether the amount is a range.
    """
    if isinstance(amount, AmountAbsolute):
        return float(amount.amount), 0.0, False
    if isinstance(amount, AmountRelative):
        return 0.0, amount.numerator / amount.denominator, False
    if isinstance(amount, AmountRange):
        return (amount.min + amount.max) / 2, 0.0, True

    raise ValueError(f"Unsupported Amount variant: {type(amount).__name__}")


class _MirrorEnum(SupportsInt, Protocol):
    @staticmethod
    def members() -> "list[Any]":
        ...


def _field[E, V](cls: type[E], get: Callable[[E], V]) -> Iterator[V]:
    """Yield one field across every catalog instance of an Effect kind type.

    Parameters
    ----------
    cls : type[E]
        The Effect kind type.
    get : Callable[[E], V]
        The field's getter, called on each instance.

    Yields
    ------
    V
        The field of one catalog instance of `cls`.
    """
    effect_kinds: list[E] = _BY_TYPE.get(cls, [])
    for effect_kind in effect_kinds:
        yield get(effect_kind)


def _cap(*specs: Iterable[Amount | float], floor: float = 1.0) -> float:
    """Return the max |value| over catalog fields sharing a physical scale.

    Parameters
    ----------
    *specs : Iterable[Amount | float]
        Each field's values; an Amount counts as its absolute part, a range as its midpoint.
    floor : float, default 1.0
        The smallest cap returned.

    Returns
    -------
    float
        The largest |value|, at least `floor`.
    """
    max_ = floor
    for spec in specs:
        for value in spec:
            if isinstance(value, (AmountAbsolute, AmountRelative, AmountRange)):
                value_scalar = _amount_parts(value)[0]
            else:
                value_scalar = float(value)

            max_ = max(max_, abs(value_scalar))

    return max_


def _vocabulary[M: _MirrorEnum](*specs: Iterable[M | list[M]]) -> dict[M, int]:
    """Build a catalog-derived identity vocabulary; index 0 is reserved as unseen.

    Parameters
    ----------
    *specs : Iterable[M | list[M]]
        Each field's values; a list adds each of its names.

    Returns
    -------
    dict[M, int]
        Each name, mapped to its index from 1, in the names' int order.
    """
    names: set[M] = set()
    for spec in specs:
        for value in spec:
            names.update(value if isinstance(value, list) else [value])

    return {name: idx_name + 1 for idx_name, name in enumerate(sorted(names, key=int))}


def _index_enum[M: _MirrorEnum](enum: type[M]) -> dict[M, int]:
    """Index the engine enum's members by their integer discriminants.

    Parameters
    ----------
    enum : type[M]
        The engine enum, exposing its members in declaration order.

    Returns
    -------
    dict[M, int]
        Each member's column index.
    """
    return {member: int(member) for member in enum.members()}


def _index_union(union: UnionType) -> dict[type, int]:
    """Index the variants of an engine union in declaration order.

    Parameters
    ----------
    union : UnionType
        The engine union whose variants share a categorical channel.

    Returns
    -------
    dict[type, int]
        Each variant type's column index.
    """
    return {cls: idx_class for idx_class, cls in enumerate(get_args(union))}


_INDEX_EFFECT = _index_union(EffectKind)
_INDEX_CANDIDATE_POOL = _index_enum(CandidatePool)
_INDEX_SELECTION_KIND = _index_union(SelectionKind)
_INDEX_CANDIDATE_FILTER = _index_enum(CandidateFilter)
_INDEX_MODIFIER_KIND = _index_enum(ModifierKind)
_INDEX_REWARD_ROLL_TRIGGER = _index_enum(RewardRollTrigger)
_INDEX_DELTA_SIGN = _index_enum(DeltaSign)
_INDEX_CARD_PILE = _index_enum(CardPile)
_INDEX_CARD_KIND = _index_enum(CardKind)
_INDEX_CARD_COLOR = _index_enum(CardColor)
_INDEX_CARD_RARITY = _index_enum(CardRarity)
_INDEX_RELIC_TIER = _index_enum(RelicTier)
_INDEX_RELIC_EXCLUSION = _index_enum(RelicExclusion)
_INDEX_COST_SCOPE = _index_enum(CostScope)
_INDEX_READ_AT = _index_enum(ReadAt)
_INDEX_ROUNDING = _index_enum(Rounding)

_VOCAB_CARD = _vocabulary(
    _field(slai.EffectKindCardAdd, lambda effect_kind: effect_kind.card_name)
)
_VOCAB_RELIC = _vocabulary(
    _field(slai.EffectKindRelicGrantSpecific, lambda effect_kind: effect_kind.name),
    _field(slai.EffectKindRelicGrantPool, lambda effect_kind: effect_kind.pool),
    _field(slai.EffectKindRewardRollRelic, lambda effect_kind: effect_kind.pool),
)
_VOCAB_MONSTER = _vocabulary(
    _field(slai.EffectKindMonsterSpawn, lambda effect_kind: effect_kind.name),
    _field(slai.EffectKindMonsterSplit, lambda effect_kind: effect_kind.name),
    _field(slai.EffectKindMonsterSummon, lambda effect_kind: effect_kind.pool),
)


# Caps
_CAP_DAMAGE = _LIVE_SCALE_HEADROOM * _cap(
    _field(slai.EffectKindDamagePhysical, lambda effect_kind: effect_kind.amount),
    _field(slai.EffectKindHeelHookProc, lambda effect_kind: effect_kind.damage),
    _field(slai.EffectKindSkewerProc, lambda effect_kind: effect_kind.damage),
    _field(slai.EffectKindDamageFinisher, lambda effect_kind: effect_kind.damage),
    _field(slai.EffectKindDamageFlechettes, lambda effect_kind: effect_kind.damage),
    _field(slai.EffectKindDamageMindBlast, lambda effect_kind: effect_kind.damage),
    _field(slai.EffectKindBombArm, lambda effect_kind: effect_kind.damage),
    _field(slai.EffectKindRitualDaggerProc, lambda effect_kind: effect_kind.bump),
    _field(slai.EffectKindGlassKnifeDecay, lambda effect_kind: effect_kind.delta),
)
_CAP_INSTANCES = _cap(
    _field(slai.EffectKindDamagePhysical, lambda effect_kind: effect_kind.instances)
)
_CAP_DAMAGE_TOTAL = _LIVE_SCALE_HEADROOM * _cap(
    _field(
        slai.EffectKindDamagePhysical,
        lambda effect_kind: effect_kind.amount * effect_kind.instances,
    )
)
_CAP_BLOCK = _LIVE_SCALE_HEADROOM * _cap(
    _field(slai.EffectKindBlockGain, lambda effect_kind: effect_kind.amount),
    _field(slai.EffectKindEscapePlanCheck, lambda effect_kind: effect_kind.block),
)
_CAP_HEALTH = _cap(
    _field(slai.EffectKindHealthDelta, lambda effect_kind: effect_kind.amount),
    _field(slai.EffectKindHealthSet, lambda effect_kind: effect_kind.amount),
    _field(slai.EffectKindMaxHealthDelta, lambda effect_kind: effect_kind.amount),
)
_CAP_GOLD = _cap(
    _field(slai.EffectKindGoldDelta, lambda effect_kind: effect_kind.amount),
    _field(slai.EffectKindHandOfGreedProc, lambda effect_kind: effect_kind.gold),
    _field(slai.EffectKindRewardRollGold, lambda effect_kind: effect_kind.amount),
)
_CAP_ENERGY = _cap(
    _field(slai.EffectKindEnergyDelta, lambda effect_kind: effect_kind.amount),
    _field(slai.EffectKindSneakyStrikeProc, lambda effect_kind: effect_kind.energy),
)
_CAP_STACKS = _cap(
    _field(slai.EffectKindModifierDelta, lambda effect_kind: effect_kind.stacks),
    _field(slai.EffectKindStrengthLoseTemp, lambda effect_kind: effect_kind.stacks),
)
_CAP_COUNT = max(
    _cap(
        _field(slai.EffectKindCardAdd, lambda effect_kind: effect_kind.count),
        _field(slai.EffectKindCardAddRandom, lambda effect_kind: effect_kind.count),
        _field(slai.EffectKindCardDiscoverSelect, lambda effect_kind: effect_kind.copies),
        _field(slai.EffectKindCardDraw, lambda effect_kind: effect_kind.count),
        _field(slai.EffectKindCardDrawIfNoAttacks, lambda effect_kind: effect_kind.count),
        _field(slai.EffectKindCardDrawUpTo, lambda effect_kind: effect_kind.amount),
        _field(slai.EffectKindCardDiscoverRoll, lambda effect_kind: effect_kind.count),
        _field(slai.EffectKindRewardRollPotions, lambda effect_kind: effect_kind.count),
    ),
    float(MAX_SIZE_CARD_PILE_HAND),
)
_CAP_DELTA = _cap(_field(slai.EffectKindEventAdvanceStage, lambda effect_kind: effect_kind.delta))
_CAP_FACTOR = _cap(_field(slai.EffectKindModifierMultiply, lambda effect_kind: effect_kind.factor))
_CAP_COST = _cap(_field(slai.EffectKindSetCostOverride, lambda effect_kind: effect_kind.amount))
_CAP_TURNS = float(slai.BOMB_FUSE_TURNS)
_CAP_SELECT_COUNT = float(MAX_SIZE_CARD_PILE_HAND)
_CAP_RELIC_POOL_SIZE = _cap(
    _field(slai.EffectKindRelicGrantPool, lambda effect_kind: len(effect_kind.pool)),
    _field(slai.EffectKindRewardRollRelic, lambda effect_kind: len(effect_kind.pool)),
)

# Each magnitude's two-hot knots: every integer up to here, then each square past it
_LINEAR_SQRT_THRESHOLD = 25


def _bucket_width(cap: float) -> int:
    """Return the number of linear-then-square-root buckets through the channel's cap.

    Parameters
    ----------
    cap : float
        The channel's nonnegative magnitude cap.

    Returns
    -------
    int
        One column per integer up to _LINEAR_SQRT_THRESHOLD, then one per square-root step.
    """
    return get_piecewise_dim(1, int(cap), _LINEAR_SQRT_THRESHOLD)


# The multi-hot channels' widths
_DIM_CANDIDATE_FILTER = len(_INDEX_CANDIDATE_FILTER)
_DIM_RELIC_NAME = len(_VOCAB_RELIC) + 1
_DIM_MONSTER_NAME = len(_VOCAB_MONSTER) + 1

# The multi-hot channels' nonzeros: the most columns any catalog Effect sets in each
_MAX_CANDIDATE_FILTERS = int(
    _cap(
        len(set(effect_template.target_rule.filters))
        for effect_template in catalog_effect_templates()
        if effect_template.target_rule is not None
    )
)
_MAX_RELIC_NAMES = int(
    _cap(
        _field(slai.EffectKindRelicGrantPool, lambda effect_kind: len(set(effect_kind.pool))),
        _field(slai.EffectKindRewardRollRelic, lambda effect_kind: len(set(effect_kind.pool))),
    )
)
_MAX_MONSTER_NAMES = int(
    _cap(_field(slai.EffectKindMonsterSummon, lambda effect_kind: len(set(effect_kind.pool))))
)

_CHANNEL_LAYOUT_EFFECT, _alloc = make_channel_allocator()

# Effect's kind: one-hot over the EffectKind union
_OFF_EFFECT_KIND = _alloc("effect_kind", len(_INDEX_EFFECT))

# Target
_OFF_TARGETED = _alloc("targeted")
_OFF_CANDIDATE_POOL = _alloc("candidate_pool", len(_INDEX_CANDIDATE_POOL))
_OFF_SELECTION_KIND = _alloc("selection_kind", len(_INDEX_SELECTION_KIND))
_OFF_SELECT_COUNT = _alloc("select_count")
_OFF_SELECT_COUNT_BUCKETS = _alloc("select_count_buckets", _bucket_width(_CAP_SELECT_COUNT))
_OFF_CANDIDATE_FILTER = _alloc("candidate_filter", _DIM_CANDIDATE_FILTER, _MAX_CANDIDATE_FILTERS)
_OFF_EFFECT_SOURCE = _alloc("effect_source", len(EffectSource))

# Categorical params, named for the engine type they one-hot
_OFF_MODIFIER_KIND = _alloc("modifier_kind", len(_INDEX_MODIFIER_KIND))
_OFF_MODIFIER_BUFF = _alloc("modifier_buff")
_OFF_DELTA_SIGN = _alloc("delta_sign", len(_INDEX_DELTA_SIGN))
_OFF_CARD_PILE = _alloc("card_pile", len(_INDEX_CARD_PILE))
_OFF_CARD_KIND = _alloc("card_kind", len(_INDEX_CARD_KIND))
_OFF_CARD_COLOR = _alloc("card_color", len(_INDEX_CARD_COLOR))
_OFF_CARD_RARITY = _alloc("card_rarity", len(_INDEX_CARD_RARITY))
_OFF_RELIC_TIER = _alloc("relic_tier", len(_INDEX_RELIC_TIER))
_OFF_RELIC_EXCLUSION = _alloc("relic_exclusion", len(_INDEX_RELIC_EXCLUSION))
_OFF_COST_SCOPE = _alloc("cost_scope", len(_INDEX_COST_SCOPE))
_OFF_COST_ZERO_PRESENT = _alloc("cost_zero_present")
_OFF_REWARD_ROLL_TRIGGER = _alloc("reward_roll_trigger", len(_INDEX_REWARD_ROLL_TRIGGER))
_OFF_READ_AT = _alloc("read_at", len(_INDEX_READ_AT))
_OFF_ROUNDING = _alloc("rounding", len(_INDEX_ROUNDING))

# Identity vocabularies, named for the engine name enum (index 0 = unseen)
_OFF_CARD_NAME = _alloc("card_name", len(_VOCAB_CARD) + 1)
_OFF_RELIC_NAME = _alloc("relic_name", _DIM_RELIC_NAME, _MAX_RELIC_NAMES)
_OFF_MONSTER_NAME = _alloc("monster_name", _DIM_MONSTER_NAME, _MAX_MONSTER_NAMES)
_OFF_RELIC_POOL_SIZE = _alloc("relic_pool_size")

# Magnitudes, one per physical unit
_OFF_DAMAGE = _alloc("damage")
_OFF_DAMAGE_BUCKETS = _alloc("damage_buckets", _bucket_width(_CAP_DAMAGE), 2)
_OFF_INSTANCES = _alloc("instances")
_OFF_INSTANCES_BUCKETS = _alloc("instances_buckets", _bucket_width(_CAP_INSTANCES))
_OFF_DAMAGE_TOTAL = _alloc("damage_total")
_OFF_DAMAGE_TOTAL_BUCKETS = _alloc("damage_total_buckets", _bucket_width(_CAP_DAMAGE_TOTAL), 2)
_OFF_BLOCK = _alloc("block")
_OFF_BLOCK_BUCKETS = _alloc("block_buckets", _bucket_width(_CAP_BLOCK), 2)
_OFF_HEALTH_ABSOLUTE = _alloc("health_absolute")
_OFF_HEALTH_BUCKETS = _alloc("health_buckets", _bucket_width(_CAP_HEALTH))
_OFF_HEALTH_RELATIVE = _alloc("health_relative")
_OFF_GOLD_ABSOLUTE = _alloc("gold_absolute")
_OFF_GOLD_BUCKETS = _alloc("gold_buckets", _bucket_width(_CAP_GOLD), 2)
_OFF_GOLD_RELATIVE = _alloc("gold_relative")
_OFF_AMOUNT_IS_RANGE = _alloc("amount_is_range")
_OFF_ENERGY = _alloc("energy")
_OFF_STACKS = _alloc("stacks")
_OFF_STACKS_NEGATIVE = _alloc("stacks_negative")
_OFF_STACKS_BUCKETS = _alloc("stacks_buckets", _bucket_width(_CAP_STACKS), 2)
_OFF_COUNT = _alloc("count")
_OFF_DELTA = _alloc("delta")
_OFF_CHANCE = _alloc("chance")
_OFF_FACTOR = _alloc("factor")
_OFF_COST = _alloc("cost")
_OFF_TURNS = _alloc("turns")

# Boolean flags, named for the engine field
_OFF_ADVANCE_ON_MISS = _alloc("advance_on_miss")
_OFF_BLOCK_FROM_HIT = _alloc("block_from_hit")
_OFF_BOTTOM = _alloc("bottom")
_OFF_CHOOSE_DISCARDS = _alloc("choose_discards")
_OFF_COLORLESS = _alloc("colorless")
_OFF_ESCAPED_CHARACTER = _alloc("escaped_character")
_OFF_FREE = _alloc("free")
_OFF_IF_POISONED = _alloc("if_poisoned")
_OFF_LIFESTEAL = _alloc("lifesteal")
_OFF_LIMITED = _alloc("limited")
_OFF_ON_OWNER = _alloc("on_owner")
_OFF_ONLY_REDUCE = _alloc("only_reduce")
_OFF_RANDOM = _alloc("random")
_OFF_RARE_ONLY = _alloc("rare_only")
_OFF_UNIFORM = _alloc("uniform")
_OFF_UPGRADED = _alloc("upgraded")

# (float channel, bucket block, cap) — buckets derive from the final raw floats
_BUCKET_META: tuple[tuple[int, int, float], ...] = (
    (_OFF_SELECT_COUNT, _OFF_SELECT_COUNT_BUCKETS, _CAP_SELECT_COUNT),
    (_OFF_DAMAGE, _OFF_DAMAGE_BUCKETS, _CAP_DAMAGE),
    (_OFF_INSTANCES, _OFF_INSTANCES_BUCKETS, _CAP_INSTANCES),
    (_OFF_DAMAGE_TOTAL, _OFF_DAMAGE_TOTAL_BUCKETS, _CAP_DAMAGE_TOTAL),
    (_OFF_BLOCK, _OFF_BLOCK_BUCKETS, _CAP_BLOCK),
    (_OFF_HEALTH_ABSOLUTE, _OFF_HEALTH_BUCKETS, _CAP_HEALTH),
    (_OFF_GOLD_ABSOLUTE, _OFF_GOLD_BUCKETS, _CAP_GOLD),
    (_OFF_STACKS, _OFF_STACKS_BUCKETS, _CAP_STACKS),
)

# Total
ENCODING_DIM_EFFECT = sum(w for _, w, _ in _CHANNEL_LAYOUT_EFFECT)

# Most nonzero columns an Effect row holds
ENCODING_DIM_EFFECT_SPARSE = sum(nonzeros for _, _, nonzeros in _CHANNEL_LAYOUT_EFFECT)


class _NormMode(StrEnum):
    SQRT = auto()
    LINEAR = auto()
    SCALE = auto()  # Divided by its scale, then clipped to [-MAX_SCALED, MAX_SCALED]


# (offset, cap or SCALE's scale, mode) for every non-unit channel
_NORM_META: tuple[tuple[int, float, _NormMode], ...] = (
    (_OFF_SELECT_COUNT, _CAP_SELECT_COUNT, _NormMode.LINEAR),
    (_OFF_RELIC_POOL_SIZE, _CAP_RELIC_POOL_SIZE, _NormMode.LINEAR),
    (_OFF_DAMAGE, SCALE_HEALTH, _NormMode.SCALE),
    (_OFF_INSTANCES, _CAP_INSTANCES, _NormMode.LINEAR),
    (_OFF_DAMAGE_TOTAL, SCALE_HEALTH, _NormMode.SCALE),
    (_OFF_BLOCK, SCALE_HEALTH, _NormMode.SCALE),
    (_OFF_HEALTH_ABSOLUTE, SCALE_HEALTH, _NormMode.SCALE),
    (_OFF_GOLD_ABSOLUTE, SCALE_GOLD, _NormMode.SCALE),
    (_OFF_ENERGY, _CAP_ENERGY, _NormMode.LINEAR),
    (_OFF_STACKS, _CAP_STACKS, _NormMode.SQRT),
    (_OFF_COUNT, _CAP_COUNT, _NormMode.LINEAR),
    (_OFF_DELTA, _CAP_DELTA, _NormMode.LINEAR),
    (_OFF_CHANCE, 100.0, _NormMode.LINEAR),
    (_OFF_FACTOR, _CAP_FACTOR, _NormMode.LINEAR),
    (_OFF_COST, _CAP_COST, _NormMode.LINEAR),
    (_OFF_TURNS, _CAP_TURNS, _NormMode.LINEAR),
)

_NP_SCALED_MASK = np.zeros(ENCODING_DIM_EFFECT, dtype=bool)
_NP_CAP = np.ones(ENCODING_DIM_EFFECT, dtype=np.float32)
_NP_DIVISOR = np.ones(ENCODING_DIM_EFFECT, dtype=np.float32)
_NP_SQRT_MASK = np.zeros(ENCODING_DIM_EFFECT, dtype=bool)
for _off, _cap_value, _mode in _NORM_META:
    _NP_SCALED_MASK[_off] = True
    _NP_CAP[_off] = _cap_value * MAX_SCALED if _mode == _NormMode.SCALE else _cap_value
    _NP_DIVISOR[_off] = _cap_value
    _NP_SQRT_MASK[_off] = _mode == _NormMode.SQRT

# Only the _NORM_META channels need scaling at all
_NP_SCALED_IDX = np.nonzero(_NP_SCALED_MASK)[0]
_NP_CAP_SCALED = _NP_CAP[_NP_SCALED_IDX]
_NP_DIVISOR_SCALED = _NP_DIVISOR[_NP_SCALED_IDX]
_NP_SQRT_MASK_SCALED = _NP_SQRT_MASK[_NP_SCALED_IDX]
_NP_SQRT_MASK_SCALED_INV = ~_NP_SQRT_MASK_SCALED


# Per-effect-kind encoders
def _write_amount(np_out: np.ndarray, amount: Amount, off_abs: int, off_rel: int) -> None:
    """Write an Amount union into absolute/relative channels, plus the shared range flag.

    Parameters
    ----------
    np_out : np.ndarray
        (ENCODING_DIM_EFFECT,) float32. The Effect's raw row, updated in place.
    amount : Amount
        The amount; a relative one also writes its ReadAt and Rounding one-hots.
    off_abs : int
        The absolute channel's column.
    off_rel : int
        The relative channel's column.
    """
    absolute, relative, is_range = _amount_parts(amount)
    np_out[off_abs] += absolute
    np_out[off_rel] += relative
    if is_range:
        np_out[_OFF_AMOUNT_IS_RANGE] = 1.0

    # A fraction also says which value it reads and how it rounds
    if isinstance(amount, AmountRelative):
        np_out[_OFF_READ_AT + _INDEX_READ_AT[amount.read_at]] = 1.0
        np_out[_OFF_ROUNDING + _INDEX_ROUNDING[amount.rounding]] = 1.0


def _cost_zero(np_out: np.ndarray, value: CostScope | None) -> None:
    """Write an Optional[CostScope]: a presence flag plus the scope one-hot.

    Parameters
    ----------
    np_out : np.ndarray
        (ENCODING_DIM_EFFECT,) float32. The Effect's raw row, updated in place.
    value : CostScope | None
        The Effect's `cost_zero` scope; None writes nothing.
    """
    if value is not None:
        np_out[_OFF_COST_ZERO_PRESENT] = 1.0
        np_out[_OFF_COST_SCOPE + _INDEX_COST_SCOPE[value]] = 1.0


def _encode_block_gain(np_out: np.ndarray, effect_kind: slai.EffectKindBlockGain) -> None:
    np_out[_OFF_BLOCK] += effect_kind.amount


def _encode_bomb_arm(np_out: np.ndarray, effect_kind: slai.EffectKindBombArm) -> None:
    np_out[_OFF_DAMAGE] += effect_kind.damage
    np_out[_OFF_TURNS] += effect_kind.turns


def _encode_card_add(np_out: np.ndarray, effect_kind: slai.EffectKindCardAdd) -> None:
    np_out[_OFF_CARD_NAME + _VOCAB_CARD.get(effect_kind.card_name, 0)] = 1.0
    np_out[_OFF_COUNT] += effect_kind.count
    np_out[_OFF_CARD_PILE + _INDEX_CARD_PILE[effect_kind.card_pile]] = 1.0
    if effect_kind.upgraded:
        np_out[_OFF_UPGRADED] = 1.0


def _encode_card_add_random(np_out: np.ndarray, effect_kind: slai.EffectKindCardAddRandom) -> None:
    np_out[_OFF_CARD_COLOR + _INDEX_CARD_COLOR[effect_kind.color]] = 1.0
    _cost_zero(np_out, effect_kind.cost_zero)
    np_out[_OFF_COUNT] += effect_kind.count
    if effect_kind.card_kind is not None:
        np_out[_OFF_CARD_KIND + _INDEX_CARD_KIND[effect_kind.card_kind]] = 1.0
    np_out[_OFF_CARD_PILE + _INDEX_CARD_PILE[effect_kind.card_pile]] = 1.0
    if effect_kind.rarity is not None:
        np_out[_OFF_CARD_RARITY + _INDEX_CARD_RARITY[effect_kind.rarity]] = 1.0
    if effect_kind.upgraded:
        np_out[_OFF_UPGRADED] = 1.0


def _encode_card_discover_select(
    np_out: np.ndarray, effect_kind: slai.EffectKindCardDiscoverSelect
) -> None:
    np_out[_OFF_COUNT] += effect_kind.copies
    _cost_zero(np_out, effect_kind.cost_zero)
    np_out[_OFF_CARD_PILE + _INDEX_CARD_PILE[effect_kind.card_pile]] = 1.0


def _encode_card_discover_roll(
    np_out: np.ndarray, effect_kind: slai.EffectKindCardDiscoverRoll
) -> None:
    np_out[_OFF_CARD_COLOR + _INDEX_CARD_COLOR[effect_kind.color]] = 1.0
    np_out[_OFF_COUNT] += effect_kind.count
    if effect_kind.card_kind is not None:
        np_out[_OFF_CARD_KIND + _INDEX_CARD_KIND[effect_kind.card_kind]] = 1.0


def _encode_card_draw(np_out: np.ndarray, effect_kind: slai.EffectKindCardDraw) -> None:
    np_out[_OFF_COUNT] += effect_kind.count


def _encode_card_draw_if_no_attacks(
    np_out: np.ndarray, effect_kind: slai.EffectKindCardDrawIfNoAttacks
) -> None:
    np_out[_OFF_COUNT] += effect_kind.count


def _encode_card_draw_up_to(np_out: np.ndarray, effect_kind: slai.EffectKindCardDrawUpTo) -> None:
    np_out[_OFF_COUNT] += effect_kind.amount


def _encode_card_duplicate(np_out: np.ndarray, effect_kind: slai.EffectKindCardDuplicate) -> None:
    np_out[_OFF_CARD_PILE + _INDEX_CARD_PILE[effect_kind.card_pile]] = 1.0


def _encode_card_move(np_out: np.ndarray, effect_kind: slai.EffectKindCardMove) -> None:
    _cost_zero(np_out, effect_kind.cost_zero)
    np_out[_OFF_CARD_PILE + _INDEX_CARD_PILE[effect_kind.card_pile]] = 1.0


def _encode_card_setup_select(
    np_out: np.ndarray, effect_kind: slai.EffectKindCardSetupSelect
) -> None:
    if effect_kind.bottom:
        np_out[_OFF_BOTTOM] = 1.0
    if effect_kind.free:
        np_out[_OFF_FREE] = 1.0


def _encode_card_transform(np_out: np.ndarray, effect_kind: slai.EffectKindCardTransform) -> None:
    if effect_kind.upgraded:
        np_out[_OFF_UPGRADED] = 1.0


def _encode_combat_end(np_out: np.ndarray, effect_kind: slai.EffectKindCombatEnd) -> None:
    if effect_kind.escaped_character:
        np_out[_OFF_ESCAPED_CHARACTER] = 1.0


def _encode_damage_finisher(
    np_out: np.ndarray, effect_kind: slai.EffectKindDamageFinisher
) -> None:
    np_out[_OFF_DAMAGE] += effect_kind.damage


def _encode_damage_flechettes(
    np_out: np.ndarray, effect_kind: slai.EffectKindDamageFlechettes
) -> None:
    np_out[_OFF_DAMAGE] += effect_kind.damage


def _encode_damage_mind_blast(
    np_out: np.ndarray, effect_kind: slai.EffectKindDamageMindBlast
) -> None:
    np_out[_OFF_DAMAGE] += effect_kind.damage


def _encode_damage_physical(
    np_out: np.ndarray, effect_kind: slai.EffectKindDamagePhysical
) -> None:
    np_out[_OFF_DAMAGE] += effect_kind.amount
    if effect_kind.block_from_hit:
        np_out[_OFF_BLOCK_FROM_HIT] = 1.0
    if effect_kind.if_poisoned:
        np_out[_OFF_IF_POISONED] = 1.0
    np_out[_OFF_INSTANCES] += effect_kind.instances
    np_out[_OFF_DAMAGE_TOTAL] += effect_kind.amount * effect_kind.instances
    if effect_kind.lifesteal:
        np_out[_OFF_LIFESTEAL] = 1.0


def _encode_damage_deal(np_out: np.ndarray, effect_kind: slai.EffectKindDamageDeal) -> None:
    np_out[_OFF_DAMAGE] += effect_kind.amount
    if effect_kind.lifesteal:
        np_out[_OFF_LIFESTEAL] = 1.0


def _encode_energy_delta(np_out: np.ndarray, effect_kind: slai.EffectKindEnergyDelta) -> None:
    np_out[_OFF_ENERGY] += effect_kind.amount
    np_out[_OFF_DELTA_SIGN + _INDEX_DELTA_SIGN[effect_kind.sign]] = 1.0


def _encode_escape_plan_check(
    np_out: np.ndarray, effect_kind: slai.EffectKindEscapePlanCheck
) -> None:
    np_out[_OFF_BLOCK] += effect_kind.block


def _encode_event_advance_stage(
    np_out: np.ndarray, effect_kind: slai.EffectKindEventAdvanceStage
) -> None:
    np_out[_OFF_DELTA] += effect_kind.delta


def _encode_gamble(np_out: np.ndarray, effect_kind: slai.EffectKindGamble) -> None:
    if effect_kind.choose_discards:
        np_out[_OFF_CHOOSE_DISCARDS] = 1.0


def _encode_glass_knife_decay(
    np_out: np.ndarray, effect_kind: slai.EffectKindGlassKnifeDecay
) -> None:
    np_out[_OFF_DAMAGE] += effect_kind.delta


def _encode_gold_delta(np_out: np.ndarray, effect_kind: slai.EffectKindGoldDelta) -> None:
    _write_amount(np_out, effect_kind.amount, _OFF_GOLD_ABSOLUTE, _OFF_GOLD_RELATIVE)
    np_out[_OFF_DELTA_SIGN + _INDEX_DELTA_SIGN[effect_kind.sign]] = 1.0


def _encode_hand_of_greed_proc(
    np_out: np.ndarray, effect_kind: slai.EffectKindHandOfGreedProc
) -> None:
    np_out[_OFF_GOLD_ABSOLUTE] += effect_kind.gold


def _encode_health_delta(np_out: np.ndarray, effect_kind: slai.EffectKindHealthDelta) -> None:
    _write_amount(np_out, effect_kind.amount, _OFF_HEALTH_ABSOLUTE, _OFF_HEALTH_RELATIVE)
    np_out[_OFF_DELTA_SIGN + _INDEX_DELTA_SIGN[effect_kind.sign]] = 1.0


def _encode_health_set(np_out: np.ndarray, effect_kind: slai.EffectKindHealthSet) -> None:
    _write_amount(np_out, effect_kind.amount, _OFF_HEALTH_ABSOLUTE, _OFF_HEALTH_RELATIVE)


def _encode_heel_hook_proc(np_out: np.ndarray, effect_kind: slai.EffectKindHeelHookProc) -> None:
    np_out[_OFF_DAMAGE] += effect_kind.damage


def _encode_joust_bet(np_out: np.ndarray, effect_kind: slai.EffectKindJoustBet) -> None:
    if effect_kind.on_owner:
        np_out[_OFF_ON_OWNER] = 1.0


def _encode_max_health_delta(
    np_out: np.ndarray, effect_kind: slai.EffectKindMaxHealthDelta
) -> None:
    _write_amount(np_out, effect_kind.amount, _OFF_HEALTH_ABSOLUTE, _OFF_HEALTH_RELATIVE)
    np_out[_OFF_DELTA_SIGN + _INDEX_DELTA_SIGN[effect_kind.sign]] = 1.0


def _encode_modifier_delta(np_out: np.ndarray, effect_kind: slai.EffectKindModifierDelta) -> None:
    np_out[_OFF_MODIFIER_KIND + _INDEX_MODIFIER_KIND[effect_kind.modifier_kind]] = 1.0
    if effect_kind.modifier_kind.is_buff:
        np_out[_OFF_MODIFIER_BUFF] = 1.0
    np_out[_OFF_STACKS] += effect_kind.stacks


def _encode_modifier_multiply(
    np_out: np.ndarray, effect_kind: slai.EffectKindModifierMultiply
) -> None:
    np_out[_OFF_FACTOR] += effect_kind.factor
    np_out[_OFF_MODIFIER_KIND + _INDEX_MODIFIER_KIND[effect_kind.modifier_kind]] = 1.0
    if effect_kind.modifier_kind.is_buff:
        np_out[_OFF_MODIFIER_BUFF] = 1.0


def _encode_monster_spawn(np_out: np.ndarray, effect_kind: slai.EffectKindMonsterSpawn) -> None:
    np_out[_OFF_MONSTER_NAME + _VOCAB_MONSTER.get(effect_kind.name, 0)] = 1.0


def _encode_reward_roll_cards(
    np_out: np.ndarray, effect_kind: slai.EffectKindRewardRollCards
) -> None:
    np_out[_OFF_COUNT] += effect_kind.bundles
    np_out[_OFF_REWARD_ROLL_TRIGGER + _INDEX_REWARD_ROLL_TRIGGER[effect_kind.trigger]] = 1.0


def _encode_monster_split(np_out: np.ndarray, effect_kind: slai.EffectKindMonsterSplit) -> None:
    np_out[_OFF_MONSTER_NAME + _VOCAB_MONSTER.get(effect_kind.name, 0)] = 1.0


def _encode_monster_summon(np_out: np.ndarray, effect_kind: slai.EffectKindMonsterSummon) -> None:
    # Each name's share of the pool
    for name in effect_kind.pool:
        np_out[_OFF_MONSTER_NAME + _VOCAB_MONSTER.get(name, 0)] += 1 / len(effect_kind.pool)


def _encode_modifier_remove(
    np_out: np.ndarray, effect_kind: slai.EffectKindModifierRemove
) -> None:
    np_out[_OFF_MODIFIER_KIND + _INDEX_MODIFIER_KIND[effect_kind.modifier_kind]] = 1.0
    np_out[_OFF_MODIFIER_BUFF] = float(effect_kind.modifier_kind.is_buff)


def _encode_hexaghost_burn_increase(
    np_out: np.ndarray, effect_kind: slai.EffectKindHexaghostBurnIncrease
) -> None:
    np_out[_OFF_COUNT] += effect_kind.count


def _encode_neow_cards_roll(np_out: np.ndarray, effect_kind: slai.EffectKindNeowCardsRoll) -> None:
    if effect_kind.colorless:
        np_out[_OFF_COLORLESS] = 1.0
    if effect_kind.rare_only:
        np_out[_OFF_RARE_ONLY] = 1.0


def _encode_potion_add_random(
    np_out: np.ndarray, effect_kind: slai.EffectKindPotionAddRandom
) -> None:
    if effect_kind.limited:
        np_out[_OFF_LIMITED] = 1.0
    if effect_kind.uniform:
        np_out[_OFF_UNIFORM] = 1.0


def _encode_relic_grant_pool(
    np_out: np.ndarray, effect_kind: slai.EffectKindRelicGrantPool
) -> None:
    for name in effect_kind.pool:
        np_out[_OFF_RELIC_NAME + _VOCAB_RELIC.get(name, 0)] = 1.0
    np_out[_OFF_RELIC_POOL_SIZE] += len(effect_kind.pool)


def _encode_relic_grant_random(
    np_out: np.ndarray, effect_kind: slai.EffectKindRelicGrantRandom
) -> None:
    np_out[_OFF_RELIC_EXCLUSION + _INDEX_RELIC_EXCLUSION[effect_kind.exclusion]] = 1.0
    if effect_kind.tier is not None:
        np_out[_OFF_RELIC_TIER + _INDEX_RELIC_TIER[effect_kind.tier]] = 1.0


def _encode_relic_grant_specific(
    np_out: np.ndarray, effect_kind: slai.EffectKindRelicGrantSpecific
) -> None:
    np_out[_OFF_RELIC_NAME + _VOCAB_RELIC.get(effect_kind.name, 0)] = 1.0


def _encode_reward_roll_gold(
    np_out: np.ndarray, effect_kind: slai.EffectKindRewardRollGold
) -> None:
    _write_amount(np_out, effect_kind.amount, _OFF_GOLD_ABSOLUTE, _OFF_GOLD_RELATIVE)


def _encode_reward_roll_potions(
    np_out: np.ndarray, effect_kind: slai.EffectKindRewardRollPotions
) -> None:
    np_out[_OFF_COUNT] += effect_kind.count
    np_out[_OFF_REWARD_ROLL_TRIGGER + _INDEX_REWARD_ROLL_TRIGGER[effect_kind.trigger]] = 1.0


def _encode_reward_roll_relic(
    np_out: np.ndarray, effect_kind: slai.EffectKindRewardRollRelic
) -> None:
    for name in effect_kind.pool:
        np_out[_OFF_RELIC_NAME + _VOCAB_RELIC.get(name, 0)] = 1.0
    np_out[_OFF_RELIC_POOL_SIZE] += len(effect_kind.pool)


def _encode_ritual_dagger_proc(
    np_out: np.ndarray, effect_kind: slai.EffectKindRitualDaggerProc
) -> None:
    np_out[_OFF_DAMAGE] += effect_kind.bump


def _encode_scrap_ooze_reach(
    np_out: np.ndarray, effect_kind: slai.EffectKindScrapOozeReach
) -> None:
    if effect_kind.advance_on_miss:
        np_out[_OFF_ADVANCE_ON_MISS] = 1.0
    np_out[_OFF_CHANCE] += effect_kind.chance


def _encode_set_cost_override(
    np_out: np.ndarray, effect_kind: slai.EffectKindSetCostOverride
) -> None:
    np_out[_OFF_COST] += effect_kind.amount
    if effect_kind.only_reduce:
        np_out[_OFF_ONLY_REDUCE] = 1.0
    if effect_kind.random:
        np_out[_OFF_RANDOM] = 1.0
    np_out[_OFF_COST_SCOPE + _INDEX_COST_SCOPE[effect_kind.scope]] = 1.0


def _encode_skewer_proc(np_out: np.ndarray, effect_kind: slai.EffectKindSkewerProc) -> None:
    np_out[_OFF_DAMAGE] += effect_kind.damage


def _encode_sneaky_strike_proc(
    np_out: np.ndarray, effect_kind: slai.EffectKindSneakyStrikeProc
) -> None:
    np_out[_OFF_ENERGY] += effect_kind.energy


def _encode_storm_of_steel_proc(
    np_out: np.ndarray, effect_kind: slai.EffectKindStormOfSteelProc
) -> None:
    if effect_kind.upgraded:
        np_out[_OFF_UPGRADED] = 1.0


def _encode_strength_lose_temp(
    np_out: np.ndarray, effect_kind: slai.EffectKindStrengthLoseTemp
) -> None:
    np_out[_OFF_STACKS] += effect_kind.stacks


_ENCODERS: dict[type, Callable[[np.ndarray, Any], None]] = {
    slai.EffectKindBlockGain: _encode_block_gain,
    slai.EffectKindBombArm: _encode_bomb_arm,
    slai.EffectKindCardAdd: _encode_card_add,
    slai.EffectKindCardAddRandom: _encode_card_add_random,
    slai.EffectKindCardDiscoverSelect: _encode_card_discover_select,
    slai.EffectKindCardDiscoverRoll: _encode_card_discover_roll,
    slai.EffectKindCardDraw: _encode_card_draw,
    slai.EffectKindCardDrawIfNoAttacks: _encode_card_draw_if_no_attacks,
    slai.EffectKindCardDrawUpTo: _encode_card_draw_up_to,
    slai.EffectKindCardDuplicate: _encode_card_duplicate,
    slai.EffectKindCardMove: _encode_card_move,
    slai.EffectKindCardSetupSelect: _encode_card_setup_select,
    slai.EffectKindCardTransform: _encode_card_transform,
    slai.EffectKindCombatEnd: _encode_combat_end,
    slai.EffectKindDamageFinisher: _encode_damage_finisher,
    slai.EffectKindDamageFlechettes: _encode_damage_flechettes,
    slai.EffectKindDamageMindBlast: _encode_damage_mind_blast,
    slai.EffectKindDamagePhysical: _encode_damage_physical,
    slai.EffectKindEnergyDelta: _encode_energy_delta,
    slai.EffectKindEscapePlanCheck: _encode_escape_plan_check,
    slai.EffectKindEventAdvanceStage: _encode_event_advance_stage,
    slai.EffectKindGamble: _encode_gamble,
    slai.EffectKindGlassKnifeDecay: _encode_glass_knife_decay,
    slai.EffectKindGoldDelta: _encode_gold_delta,
    slai.EffectKindHandOfGreedProc: _encode_hand_of_greed_proc,
    slai.EffectKindHealthDelta: _encode_health_delta,
    slai.EffectKindHealthSet: _encode_health_set,
    slai.EffectKindHeelHookProc: _encode_heel_hook_proc,
    slai.EffectKindJoustBet: _encode_joust_bet,
    slai.EffectKindMaxHealthDelta: _encode_max_health_delta,
    slai.EffectKindModifierDelta: _encode_modifier_delta,
    slai.EffectKindModifierMultiply: _encode_modifier_multiply,
    slai.EffectKindMonsterSpawn: _encode_monster_spawn,
    slai.EffectKindMonsterSplit: _encode_monster_split,
    slai.EffectKindMonsterSummon: _encode_monster_summon,
    slai.EffectKindRewardRollCards: _encode_reward_roll_cards,
    slai.EffectKindDamageDeal: _encode_damage_deal,
    slai.EffectKindModifierRemove: _encode_modifier_remove,
    slai.EffectKindHexaghostBurnIncrease: _encode_hexaghost_burn_increase,
    slai.EffectKindNeowCardsRoll: _encode_neow_cards_roll,
    slai.EffectKindPotionAddRandom: _encode_potion_add_random,
    slai.EffectKindRelicGrantPool: _encode_relic_grant_pool,
    slai.EffectKindRelicGrantRandom: _encode_relic_grant_random,
    slai.EffectKindRelicGrantSpecific: _encode_relic_grant_specific,
    slai.EffectKindRewardRollGold: _encode_reward_roll_gold,
    slai.EffectKindRewardRollPotions: _encode_reward_roll_potions,
    slai.EffectKindRewardRollRelic: _encode_reward_roll_relic,
    slai.EffectKindRitualDaggerProc: _encode_ritual_dagger_proc,
    slai.EffectKindScrapOozeReach: _encode_scrap_ooze_reach,
    slai.EffectKindSetCostOverride: _encode_set_cost_override,
    slai.EffectKindSkewerProc: _encode_skewer_proc,
    slai.EffectKindSneakyStrikeProc: _encode_sneaky_strike_proc,
    slai.EffectKindStormOfSteelProc: _encode_storm_of_steel_proc,
    slai.EffectKindStrengthLoseTemp: _encode_strength_lose_temp,
}


def _encode_effect_row_into(
    effect_kind: EffectKind, target_rule: TargetRule | None, np_out: np.ndarray
) -> None:
    """Write one Effect's RAW (un-normalized) features into `np_out`.

    Parameters
    ----------
    effect_kind : EffectKind
        The kind of the Effect to encode.
    target_rule : TargetRule | None
        The rule its targets resolve by; None when it resolves no target.
    np_out : np.ndarray
        (ENCODING_DIM_EFFECT,) float32. A zeroed row, written in place.
    """

    # Effect's kind
    np_out[_OFF_EFFECT_KIND + _INDEX_EFFECT[type(effect_kind)]] = 1.0

    if target_rule is not None:
        np_out[_OFF_TARGETED] = 1.0
        np_out[_OFF_CANDIDATE_POOL + _INDEX_CANDIDATE_POOL[target_rule.candidate_pool]] = 1.0
        selection_kind = target_rule.selection_kind
        np_out[_OFF_SELECTION_KIND + _INDEX_SELECTION_KIND[type(selection_kind)]] = 1.0
        np_out[_OFF_SELECT_COUNT] = float(getattr(selection_kind, "count", 1))

        # Multi-hot over the target's filters; an empty list keeps every candidate
        for candidate_filter in target_rule.filters:
            np_out[_OFF_CANDIDATE_FILTER + _INDEX_CANDIDATE_FILTER[candidate_filter]] = 1.0

    # Effect Type encoder
    encode = _ENCODERS.get(type(effect_kind))
    if encode is not None:
        encode(np_out, effect_kind)

    # Buckets read the final raw floats; nothing may write those channels below
    for off_float, off_bucket, cap in _BUCKET_META:
        value = np_out[off_float]
        if value:
            encode_piecewise_into(
                abs(value),
                1,
                int(cap),
                _LINEAR_SQRT_THRESHOLD,
                np_out[off_bucket:][: _bucket_width(cap)],
            )

    # Buckets are magnitude-only; keep negative stacks (Malaise) linearly separable
    np_out[_OFF_STACKS_NEGATIVE] = float(np_out[_OFF_STACKS] < 0)


def get_target_rule(effect: Effect) -> TargetRule | None:
    """Return the rule an Effect's targets resolve by.

    Parameters
    ----------
    effect : Effect
        The Effect.

    Returns
    -------
    TargetRule | None
        The rule; None when the Effect resolves no target.
    """
    target = effect.target

    return None if target is None else target.target_rule


def make_effect_row(
    effect_kind: EffectKind, target_rule: TargetRule | None, effect_source: EffectSource
) -> np.ndarray:
    """Make an Effect's row: its features, scaled, and its source's one-hot.

    Parameters
    ----------
    effect_kind : EffectKind
        The Effect's kind.
    target_rule : TargetRule | None
        The rule its targets resolve by; None when it resolves no target.
    effect_source : EffectSource
        What applies the Effect.

    Returns
    -------
    np.ndarray
        (ENCODING_DIM_EFFECT,) float32. The row.
    """
    np_row = np.zeros(ENCODING_DIM_EFFECT, dtype=np.float32)
    _encode_effect_row_into(effect_kind, target_rule, np_row)
    np_row[_OFF_EFFECT_SOURCE + effect_source] = 1.0
    _normalize_effect_row(np_row)

    return np_row


def _normalize_effect_row(np_effect_row: np.ndarray) -> None:
    """Scale the `_NORM_META` channels in place.

    Each is clipped to +/- its cap, then divided by the cap or sqrt-compressed; a SCALE channel is
    divided by its scale, clipped to [-MAX_SCALED, MAX_SCALED].

    Fancy indexing copies, so the transform runs on the gathered channels and the final
    assignment scatters them back.

    Parameters
    ----------
    np_effect_row : np.ndarray
        (ENCODING_DIM_EFFECT,) float32. A raw Effect row.
    """
    # Gather to-be-scaled entries
    np_effect_gather = np_effect_row[_NP_SCALED_IDX]

    # Clip to [-MAX_SCALED, MAX_SCALED]
    np.clip(np_effect_gather, -_NP_CAP_SCALED, _NP_CAP_SCALED, out=np_effect_gather)

    # Linear scaling
    np_effect_gather[_NP_SQRT_MASK_SCALED_INV] /= _NP_DIVISOR_SCALED[_NP_SQRT_MASK_SCALED_INV]

    # Square-root scaling
    np_value_sqrt = np_effect_gather[_NP_SQRT_MASK_SCALED]
    np_effect_gather[_NP_SQRT_MASK_SCALED] = np.sign(np_value_sqrt) * np.sqrt(
        np.abs(np_value_sqrt) / _NP_CAP_SCALED[_NP_SQRT_MASK_SCALED]
    )

    # Assign scaled entries
    np_effect_row[_NP_SCALED_IDX] = np_effect_gather
