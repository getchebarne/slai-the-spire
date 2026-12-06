from typing import get_args

import numpy as np
from slai import MAX_ENERGY_MAX
from slai import MAX_MONSTERS
from slai import NUM_CHEMICAL_X_REPEATS
from slai import CandidatePool
from slai import Card
from slai import CardColor
from slai import CardCostKind
from slai import CardCostKindXCost
from slai import CardKind
from slai import CardName
from slai import CardRarity
from slai import CostScope
from slai import Effect
from slai import EffectDamageDeal
from slai import EffectDamageFinisher
from slai import EffectDamageFlechettes
from slai import EffectDamageMindBlast
from slai import EffectDamagePhysical
from slai import EffectHeelHookProc
from slai import EffectModifierDelta
from slai import EffectModifierMultiply
from slai import EffectSkewerProc
from slai import EffectStrengthLoseTemp
from slai import GameState
from slai import ModifierKind
from slai import PlaySource
from slai import Relic
from slai import RelicName
from slai import SelectionKindAll
from slai import Target
from slai import get_card_templates

from src.rl.constants import MAX_SIZE_CARD_PILE_DRAW
from src.rl.encoding.damage import Combatant
from src.rl.encoding.damage import deal_damage
from src.rl.encoding.damage import get_stacks_of_modifier_kind
from src.rl.encoding.damage import lose_health
from src.rl.encoding.damage import make_combatant
from src.rl.encoding.layout import make_channel_allocator
from src.rl.encoding.shared import encode_shared_outgoing_into
from src.rl.encoding.shared import encode_shared_price_into
from src.rl.encoding.shared import encode_shared_stasis_slot_into
from src.rl.encoding.shared import encode_shared_tag_into
from src.rl.encoding.shared import get_record_key_price
from src.rl.tokens import get_character
from src.rl.tokens import get_entities
from src.rl.tokens import get_monster_entities
from src.rl.types import EntityKind
from src.rl.types import Outgoing
from src.rl.types import RecordKeyCard
from src.rl.types import Tag


# Enum maps, keyed by int(): the declaration-order discriminant
_IDX_OF_CARD_NAME = {card_name: int(card_name) for card_name in CardName.members()}
_IDX_OF_CARD_KIND = {card_kind: int(card_kind) for card_kind in CardKind.members()}
_IDX_OF_CARD_COLOR = {card_color: int(card_color) for card_color in CardColor.members()}
_IDX_OF_CARD_RARITY = {card_rarity: int(card_rarity) for card_rarity in CardRarity.members()}
_IDX_OF_COST_SCOPE = {scope: int(scope) for scope in CostScope.members()}
_IDX_OF_PLAY_SOURCE = {play_source: int(play_source) for play_source in PlaySource.members()}
_IDX_OF_CARD_COST_KIND = {cls: idx_class for idx_class, cls in enumerate(get_args(CardCostKind))}

# Cost, derived: the engine's largest max energy
_COST_MIN = 0
_COST_MAX = MAX_ENERGY_MAX
_COST_VECTOR_DIM = _COST_MAX - _COST_MIN + 1
_COST_OFFSET_MAX = max(
    1.0,
    max(
        (
            abs(card_template.cost_kind.offset)
            for card_template in get_card_templates()
            if isinstance(card_template.cost_kind, CardCostKindXCost)
        ),
        default=0,
    ),
)


# Per-card identity + energy + draw depth


_CHANNEL_LAYOUT_CARD, _alloc = make_channel_allocator()
_OFF_CARD_NAME = _alloc("name", len(_IDX_OF_CARD_NAME))
_OFF_CARD_KIND = _alloc("kind", len(_IDX_OF_CARD_KIND))
_OFF_CARD_COLOR = _alloc("color", len(_IDX_OF_CARD_COLOR))
_OFF_CARD_RARITY = _alloc("rarity", len(_IDX_OF_CARD_RARITY))
_OFF_CARD_COST_KIND = _alloc("cost_kind", len(_IDX_OF_CARD_COST_KIND))
_OFF_CARD_COST_SCOPE = _alloc("cost_scope", len(_IDX_OF_COST_SCOPE))
_OFF_CARD_COST_VECTOR = _alloc("cost_vector", _COST_VECTOR_DIM)
_OFF_CARD_COST_SCALAR = _alloc("cost_scalar")
_OFF_CARD_UPGRADED = _alloc("upgraded")
_OFF_CARD_EXHAUST = _alloc("exhaust")
_OFF_CARD_INNATE = _alloc("innate")
_OFF_CARD_ETHEREAL = _alloc("ethereal")
_OFF_CARD_RETAIN = _alloc("retain")
_OFF_CARD_REQUIRES_TARGET = _alloc("requires_target")
_OFF_CARD_PLAYABLE = _alloc("playable")
_OFF_CARD_ENERGY_DELTA = _alloc("energy_delta")
_OFF_CARD_COST_BASE = _alloc("cost_base")
_OFF_CARD_BOTTLED = _alloc("bottled")
_OFF_CARD_COST_OFFSET = _alloc("cost_offset")
_OFF_CARD_FREE_TO_PLAY_ONCE = _alloc("free_to_play_once")
_OFF_CARD_PLAY_SOURCE = _alloc("play_source", len(_IDX_OF_PLAY_SOURCE))
_OFF_CARD_DRAW_DEPTH = _alloc("draw_depth", MAX_SIZE_CARD_PILE_DRAW)
_OFF_CARD_DRAW_DEPTH_SCALAR = _alloc("draw_depth_scalar")
_OFF_CARD_DRAW_BELOW_SCALAR = _alloc("draw_below_scalar")

ENCODING_DIM_CARD = sum(w for _, w, _ in _CHANNEL_LAYOUT_CARD)

# Most nonzero columns a Card row holds: one per channel, each a one-hot or a scalar
ENCODING_DIM_CARD_SPARSE = sum(nonzeros for _, _, nonzeros in _CHANNEL_LAYOUT_CARD)

# Each tagged Card's Tags, by name: an upgraded Card keeps them
_TAGS_OF_CARD_NAME: dict[CardName, tuple[Tag, ...]] = {
    CardName.Accuracy: (Tag.NINJA,),
    CardName.Acrobatics: (Tag.DISCARD,),
    CardName.AfterImage: (Tag.NINJA,),
    CardName.AllOutAttack: (Tag.DISCARD,),
    CardName.AThousandCuts: (Tag.NINJA,),
    CardName.Backstab: (Tag.NINJA,),
    CardName.Bane: (Tag.POISON,),
    CardName.BladeDance: (Tag.NINJA,),
    CardName.BouncingFlask: (Tag.POISON,),
    CardName.CalculatedGamble: (Tag.DISCARD,),
    CardName.Catalyst: (Tag.POISON,),
    CardName.Choke: (Tag.NINJA,),
    CardName.CloakAndDagger: (Tag.NINJA,),
    CardName.Concentrate: (Tag.DISCARD,),
    CardName.CorpseExplosion: (Tag.POISON,),
    CardName.CripplingPoison: (Tag.POISON,),
    CardName.DaggerThrow: (Tag.DISCARD,),
    CardName.DeadlyPoison: (Tag.POISON,),
    CardName.EndlessAgony: (Tag.NINJA,),
    CardName.Envenom: (Tag.POISON, Tag.NINJA),
    CardName.Eviscerate: (Tag.DISCARD,),
    CardName.Finisher: (Tag.NINJA,),
    CardName.FlashOfSteel: (Tag.NINJA,),
    CardName.InfiniteBlades: (Tag.NINJA,),
    CardName.Neutralize: (Tag.NINJA,),
    CardName.NoxiousFumes: (Tag.POISON,),
    CardName.Panache: (Tag.NINJA,),
    CardName.PoisonedStab: (Tag.POISON,),
    CardName.Prepared: (Tag.DISCARD,),
    CardName.Reflex: (Tag.DISCARD,),
    CardName.Shiv: (Tag.NINJA,),
    CardName.SneakyStrike: (Tag.DISCARD,),
    CardName.StormOfSteel: (Tag.NINJA,),
    CardName.Survivor: (Tag.DISCARD,),
    CardName.Tactician: (Tag.DISCARD,),
    CardName.ToolsOfTheTrade: (Tag.DISCARD,),
    CardName.Unload: (Tag.DISCARD,),
}


def _cost_offset(card: Card) -> float:
    return float(card.cost_kind.offset if isinstance(card.cost_kind, CardCostKindXCost) else 0)


def encode_card_into(
    card: Card,
    energy: int,
    draw_below: int | None,
    gold: int,
    slot_holder: int | None,
    play_source: PlaySource | None,
    outgoing: Outgoing | None,
    np_own: np.ndarray,
    np_shared: np.ndarray,
) -> None:
    """Write a Card's token: its own columns, then its price, holder's slot, outgoing and Tags.

    Every input besides the Card is in the Card's record key (`get_record_key_card`), so a new
    input goes in the key too.

    Parameters
    ----------
    card : Card
        The Card.
    energy : int
        What its cost weighs against: the Character's energy in Combat, a turn's outside it.
    draw_below : int | None
        The Cards below it in the draw pile; None when its draw depth doesn't show.
    gold : int
        The Character's gold, which its price is read against.
    slot_holder : int | None
        The slot of the Monster holding it in stasis; None out of the stasis pile.
    play_source : PlaySource | None
        Its first CardPlay's source while it is queued; None out of the play queue.
    outgoing : Outgoing | None
        What playing it would take off each slot's Monster (`project_outgoing`); None out of the
        hand.
    np_own : np.ndarray
        (ENCODING_DIM_CARD,) float32. The Card's own range of its token row, written in place.
    np_shared : np.ndarray
        (ENCODING_DIM_SHARED,) float32. The token's shared block, written in place.
    """
    np_own[_OFF_CARD_NAME + _IDX_OF_CARD_NAME[card.name]] = 1.0
    np_own[_OFF_CARD_KIND + _IDX_OF_CARD_KIND[card.kind]] = 1.0
    np_own[_OFF_CARD_COLOR + _IDX_OF_CARD_COLOR[card.color]] = 1.0
    np_own[_OFF_CARD_RARITY + _IDX_OF_CARD_RARITY[card.rarity]] = 1.0
    np_own[_OFF_CARD_COST_KIND + _IDX_OF_CARD_COST_KIND[type(card.cost_kind)]] = 1.0
    if card.cost_override_scope is not None:
        np_own[_OFF_CARD_COST_SCOPE + _IDX_OF_COST_SCOPE[card.cost_override_scope]] = 1.0

    cost = max(_COST_MIN, min(card.cost, _COST_MAX))
    np_own[_OFF_CARD_COST_VECTOR + cost] = 1.0

    np_own[_OFF_CARD_COST_SCALAR] = cost / _COST_MAX
    np_own[_OFF_CARD_UPGRADED] = float(card.upgraded)
    np_own[_OFF_CARD_EXHAUST] = float(card.exhaust)
    np_own[_OFF_CARD_INNATE] = float(card.innate)
    np_own[_OFF_CARD_ETHEREAL] = float(card.ethereal)
    np_own[_OFF_CARD_RETAIN] = float(card.retain)
    np_own[_OFF_CARD_REQUIRES_TARGET] = float(card.requires_target)
    np_own[_OFF_CARD_PLAYABLE] = float(card.playable)
    np_own[_OFF_CARD_ENERGY_DELTA] = (
        max(-_COST_MAX, min(energy - card.cost, _COST_MAX)) / _COST_MAX
    )
    np_own[_OFF_CARD_COST_BASE] = max(_COST_MIN, min(card.cost_base, _COST_MAX)) / _COST_MAX
    np_own[_OFF_CARD_BOTTLED] = float(card.bottled)
    np_own[_OFF_CARD_COST_OFFSET] = _cost_offset(card) / _COST_OFFSET_MAX
    np_own[_OFF_CARD_FREE_TO_PLAY_ONCE] = float(card.free_to_play_once)
    if play_source is not None:
        np_own[_OFF_CARD_PLAY_SOURCE + _IDX_OF_PLAY_SOURCE[play_source]] = 1.0
    if card.draw_depth is not None:
        np_own[_OFF_CARD_DRAW_DEPTH + min(card.draw_depth, MAX_SIZE_CARD_PILE_DRAW - 1)] = 1.0
        np_own[_OFF_CARD_DRAW_DEPTH_SCALAR] = (
            min(card.draw_depth, MAX_SIZE_CARD_PILE_DRAW) / MAX_SIZE_CARD_PILE_DRAW
        )
    if draw_below is not None:
        np_own[_OFF_CARD_DRAW_BELOW_SCALAR] = (
            min(draw_below, MAX_SIZE_CARD_PILE_DRAW) / MAX_SIZE_CARD_PILE_DRAW
        )

    # Shop price
    encode_shared_price_into(card.price, gold, np_shared)

    # Stasis slot. Shared w/ Monsters
    if slot_holder is not None:
        encode_shared_stasis_slot_into(slot_holder, np_shared)

    # Outgoing. Shared w/ Monsters
    if outgoing is not None:
        for slot, outgoing_slot in enumerate(outgoing):
            if outgoing_slot is not None:
                health_lost, is_lethal = outgoing_slot
                encode_shared_outgoing_into(slot, health_lost, is_lethal, np_shared)

    # Tags. Shared w/ Relics and Potions
    encode_shared_tag_into(_TAGS_OF_CARD_NAME.get(card.name, ()), np_shared)


def get_record_key_card(
    card: Card,
    energy: int,
    draw_below: int | None,
    gold: int,
    slot_holder: int | None,
    play_source: PlaySource | None,
    outgoing: Outgoing | None,
) -> RecordKeyCard:
    """Make a Card's record key: its identity_hash and everything else its row reads.

    Parameters
    ----------
    card : Card
        The Card.
    energy : int
        What its cost weighs against: the Character's energy in Combat, a turn's outside it.
    draw_below : int | None
        The Cards below it in the draw pile; None when its draw depth doesn't show.
    gold : int
        The Character's gold, which its price is read against.
    slot_holder : int | None
        The slot of the Monster holding it in stasis; None out of the stasis pile.
    play_source : PlaySource | None
        Its first CardPlay's source while it is queued; None out of the play queue.
    outgoing : Outgoing | None
        What playing it would take off each slot's Monster (`project_outgoing`); None out of the
        hand.

    Returns
    -------
    RecordKeyCard
        Its identity_hash, the energy, the Cards below it, the gold when it has a price, its
        holder's slot while it is in stasis, its play source while it is queued, and what playing
        it would take off each slot's Monster while it is in the hand.
    """
    return (
        card.identity_hash,
        energy,
        draw_below,
        get_record_key_price(card.price, gold),
        slot_holder,
        play_source,
        outgoing,
    )


def _reaches_monster(target: Target | None) -> bool:
    """Return whether an Effect with `target` reaches a Monster its Card is played at.

    It does when it targets the selected Monster or every Monster, with no filter. A random
    target reaches no Monster for sure.

    Parameters
    ----------
    target : Target | None
        The Effect's target; None for an Effect without one.

    Returns
    -------
    bool
        Whether it reaches the Monster.
    """
    match target:
        case Target(candidate_pool=CandidatePool.MonsterSelected, filters=[]):
            return True
        case Target(
            candidate_pool=CandidatePool.Monsters, filters=[], selection_kind=SelectionKindAll()
        ):
            return True

    return False


def _count_debuff_attempts(
    effects_play: list[Effect],
    num_repeats: int,
    stacks_of_modifier_kind_monster: dict[ModifierKind, int],
) -> int:
    """Count the debuffs a Card's play Effects attempt on a Monster the Card is played at.

    A debuff attempt is what `process_effect_modifier_delta` reads as one, and Sadistic Nature
    hits the Monster for each one that gets past its Artifact, Shackled aside.

    Parameters
    ----------
    effects_play : list[Effect]
        The Card's play Effects.
    num_repeats : int
        The times the play repeats them: an X-cost Card's X, 1 for any other Card.
    stacks_of_modifier_kind_monster : dict[ModifierKind, int]
        The Monster's Modifiers: each kind's stacks.

    Returns
    -------
    int
        The debuff attempts, those of Shackled left out.
    """
    num_debuff_attempts = 0
    for effect in effects_play:
        # The stacks of a Modifier the Effect applies, and how many times
        match effect:
            case EffectModifierDelta():
                # An X-cost Card applies it once, with its stacks times its repeats
                modifier_kind = effect.kind
                stacks = effect.stacks * num_repeats
                num_applications = 1
            case EffectModifierMultiply():
                # A Modifier the Monster holds changes by its stacks times the factor less one
                modifier_kind = effect.kind
                stacks_monster = stacks_of_modifier_kind_monster.get(modifier_kind, 0)
                stacks = stacks_monster * (effect.factor - 1)
                num_applications = num_repeats
            case EffectStrengthLoseTemp():
                # A Strength loss, with the Shackled that gives it back behind it
                modifier_kind = ModifierKind.Strength
                stacks = -effect.stacks
                num_applications = num_repeats
            case _:
                continue

        if not _reaches_monster(effect.target):
            continue

        # A debuff attempt: stacks gained of a non-buff Modifier, or Strength or Dexterity lost
        is_debuff_attempt = (stacks > 0 and not modifier_kind.is_buff) or (
            stacks < 0 and modifier_kind in (ModifierKind.Strength, ModifierKind.Dexterity)
        )
        if is_debuff_attempt and modifier_kind != ModifierKind.Shackled:
            num_debuff_attempts += num_applications

    return num_debuff_attempts


def _land_hits(combatant_monster: Combatant, damage: int, num_hits: int) -> int:
    """Land hits of a Card on a Monster, one by one.

    Parameters
    ----------
    combatant_monster : Combatant
        The Monster's side of the walk, moved along in place.
    damage : int
        The damage of each hit.
    num_hits : int
        The hits to land.

    Returns
    -------
    int
        The hits that took HP off it.
    """
    num_hits_health_lost = 0
    for _ in range(num_hits):
        health_lost_before = combatant_monster.health_lost
        deal_damage(combatant_monster, damage, EntityKind.CARD)
        num_hits_health_lost += combatant_monster.health_lost > health_lost_before

    return num_hits_health_lost


def project_outgoing(game_state: GameState) -> dict[int, Outgoing]:
    """Return what playing each hand Card now would take off each slot's Monster.

    Each hit of the Card is the damage the game shows with it hovered over that Monster
    (`Combat.damage_card_pile_hand`), Bane's poisoned hit counted only when that Monster already
    holds Poison. Block takes the first hits, The Boot lifts a small remainder past it, and
    Invincible caps the HP lost at what it has left this turn. An area attack's values hold for
    every slot at once, a targeted Card's for aiming it at each slot.

    What the play itself sets off on that Monster lands behind the Card's hits, in the order
    `process_card_play` queues it: Panache's sweep on the play that ends its countdown, Letter
    Opener's on the Skill that ends its count, Choke's HP loss, A Thousand Cuts' sweep, then
    Skewer's hits, which the engine queues behind those. Sadistic Nature's hits land last, one
    for each debuff the play lands on the Monster past its Artifact: those of the Card's Effects
    (`_count_debuff_attempts`) and, with Envenom, the Poison of each hit of the Card that takes
    HP. On a Monster holding Curl Up or Malleable they are left out once a hit of the Card takes
    HP: its block lands ahead of them. A Card that stops for a selection sets all of it off once
    the selection is made, and it counts all the same.

    Not counted: a replay of the play (Burst, Duplication, Necronomicon), Tingsha's hit on a
    random Monster, Sadistic Nature's hit for a debuff on a random Monster (Bouncing Flask), what
    a death sets off (Minions leaving with their leader, Corpse Explosion), Hand Drill's
    Vulnerable, what a targeted Card's play sets off on the other Monsters, and that a play that
    kills the Character lands nothing queued behind its death.

    Parameters
    ----------
    game_state : GameState
        The state to read.

    Returns
    -------
    dict[int, Outgoing]
        Each hand Card's (HP lost, lethal) against each slot, by the Card's id; None at the slots
        where the engine shows it no hit and its play sets nothing off, a half-dead Monster's
        among them. Empty outside Combat.
    """
    combat = game_state.combat
    if combat is None:
        return {}

    hand = get_entities(game_state, combat.id_card_pile_hand, Card)

    # A half-dead Monster takes nothing
    monsters = [monster for monster in get_monster_entities(game_state) if not monster.half_dead]
    stacks_of_monster = {
        monster.id: get_stacks_of_modifier_kind(monster.modifiers) for monster in monsters
    }
    relic_of_relic_name = {
        relic.name: relic for relic in get_entities(game_state, game_state.id_relics, Relic)
    }
    has_boot = RelicName.Boot in relic_of_relic_name

    # What Finisher, Flechettes and an X-cost Card count, as they stand before the play
    this_turn_attacks = combat.this_turn_attacks
    num_skills_in_hand = sum(card.kind == CardKind.Skill for card in hand)
    energy = combat.energy.energy_current
    has_chemical_x = RelicName.ChemicalX in relic_of_relic_name

    # What a play sets off, as it stands before the play
    stacks_of_modifier_kind_char = get_stacks_of_modifier_kind(get_character(game_state).modifiers)
    thousand_cuts_char = stacks_of_modifier_kind_char.get(ModifierKind.ThousandCuts, 0)
    sadistic_nature_char = stacks_of_modifier_kind_char.get(ModifierKind.SadisticNature, 0)
    is_envenom_char = ModifierKind.Envenom in stacks_of_modifier_kind_char

    # Panache's sweep, on the play that ends its countdown
    damages_panache: list[int] = []
    if combat.panache_countdown == 1 and ModifierKind.Panache in stacks_of_modifier_kind_char:
        damages_panache.append(stacks_of_modifier_kind_char[ModifierKind.Panache])

    # Letter Opener's sweep, on the Skill that ends its count
    damages_letter_opener: list[int] = []
    relic = relic_of_relic_name.get(RelicName.LetterOpener)
    if relic is not None and relic.counter + 1 >= relic.counter_reset:
        damages_letter_opener = [
            effect.amount
            for effect in relic.effects_counter
            if isinstance(effect, EffectDamageDeal) and _reaches_monster(effect.target)
        ]

    outgoing_of_card: dict[int, Outgoing] = {}
    for card, damage_card in zip(hand, combat.damage_card_pile_hand):
        # Every Monster takes the first hits, only a poisoned one Bane's second, Skewer's last
        hits = hits_poisoned = hits_behind = 0
        effects_play = card.effects_play
        for effect in effects_play:
            match effect:
                case EffectDamagePhysical(if_poisoned=True):
                    hits_poisoned += effect.instances
                case EffectDamagePhysical():
                    hits += effect.instances
                case EffectDamageFinisher():
                    hits += this_turn_attacks
                case EffectDamageFlechettes():
                    hits += num_skills_in_hand
                case EffectHeelHookProc() | EffectDamageMindBlast():
                    hits += 1
                case EffectSkewerProc():
                    hits_behind += 1

        # An X-cost Card plays its Effects X times
        num_repeats = 1
        if isinstance(card.cost_kind, CardCostKindXCost):
            num_repeats = max(energy + card.cost_kind.offset, 0)
            if has_chemical_x:
                num_repeats += NUM_CHEMICAL_X_REPEATS

        # The sweeps ahead of Choke: Panache's, then Letter Opener's
        damages_sweep = damages_panache
        if damages_letter_opener and card.kind == CardKind.Skill:
            damages_sweep = damages_panache + damages_letter_opener
        has_sweep = bool(damages_sweep) or thousand_cuts_char > 0

        outgoing: list[tuple[int, bool] | None] = [None] * MAX_MONSTERS
        for monster in monsters:
            damage = damage_card[monster.slot]
            stacks_of_modifier_kind_monster = stacks_of_monster[monster.id]
            choke_monster = stacks_of_modifier_kind_monster.get(ModifierKind.Choke, 0)

            # The debuffs its Effects attempt on the Monster, and the Artifact that takes them
            num_debuff_attempts = artifact_monster = 0
            if sadistic_nature_char > 0:
                num_debuff_attempts = _count_debuff_attempts(
                    effects_play, num_repeats, stacks_of_modifier_kind_monster
                )
                artifact_monster = stacks_of_modifier_kind_monster.get(ModifierKind.Artifact, 0)

            # No entry where the engine shows the Card no hit and its play sets nothing off
            is_debuffed = num_debuff_attempts > artifact_monster
            if damage is None and not (has_sweep or choke_monster > 0 or is_debuffed):
                continue

            # The hits land one by one on a copy of its block and HP
            combatant_monster = make_combatant(
                EntityKind.MONSTER,
                monster.health,
                monster.block,
                stacks_of_modifier_kind_monster,
                has_boot=has_boot,
            )

            # The Card's own hits, all but Skewer's
            num_hits_health_lost = 0
            if damage is not None:
                hits_monster = hits
                if ModifierKind.Poison in stacks_of_modifier_kind_monster:
                    hits_monster += hits_poisoned
                num_hits_health_lost = _land_hits(
                    combatant_monster, damage, hits_monster * num_repeats
                )

            # Panache's and Letter Opener's sweeps, Choke's HP loss, then A Thousand Cuts' sweep
            for damage_sweep in damages_sweep:
                deal_damage(combatant_monster, damage_sweep, None)
            if choke_monster > 0:
                lose_health(combatant_monster, choke_monster, None)
            if thousand_cuts_char > 0:
                deal_damage(combatant_monster, thousand_cuts_char, None)

            # Skewer's hits
            if damage is not None and hits_behind > 0:
                num_hits_health_lost += _land_hits(
                    combatant_monster, damage, hits_behind * num_repeats
                )

            # Sadistic Nature's hits: one for each debuff attempt past the Monster's Artifact
            if sadistic_nature_char > 0:
                # Envenom attempts one, its Poison, behind each hit of the Card that takes HP
                if is_envenom_char:
                    num_debuff_attempts += num_hits_health_lost

                # Curl Up's or Malleable's block answers such a hit and lands ahead of them
                is_block_ahead = num_hits_health_lost > 0 and (
                    ModifierKind.CurlUp in stacks_of_modifier_kind_monster
                    or ModifierKind.Malleable in stacks_of_modifier_kind_monster
                )
                if not is_block_ahead:
                    for _ in range(num_debuff_attempts - artifact_monster):
                        deal_damage(combatant_monster, sadistic_nature_char, None)
            outgoing[monster.slot] = (combatant_monster.health_lost, combatant_monster.is_lethal)
        outgoing_of_card[card.id] = tuple(outgoing)

    return outgoing_of_card
