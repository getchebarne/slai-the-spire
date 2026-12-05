import numpy as np
from slai import MAX_MONSTERS
from slai import EffectDamageDeal
from slai import GameState
from slai import Potion
from slai import PotionName
from slai import PotionRarity

from src.rl.encoding.damage import deal_damage
from src.rl.encoding.damage import get_outgoing_slot
from src.rl.encoding.damage import get_stacks_of_modifier_kind
from src.rl.encoding.damage import make_combatant
from src.rl.encoding.damage import reaches_monster
from src.rl.encoding.layout import make_channel_allocator
from src.rl.encoding.shared import encode_shared_outgoing_into
from src.rl.encoding.shared import encode_shared_price_into
from src.rl.encoding.shared import encode_shared_tag_into
from src.rl.encoding.shared import get_record_key_price
from src.rl.tokens import get_entities
from src.rl.tokens import get_monster_entities
from src.rl.types import EntityKind
from src.rl.types import Outgoing
from src.rl.types import RecordKeyPotion
from src.rl.types import Tag


_IDX_OF_POTION_NAME = {potion_name: int(potion_name) for potion_name in PotionName.members()}
_IDX_OF_POTION_RARITY = {rarity: int(rarity) for rarity in PotionRarity.members()}


_CHANNEL_LAYOUT_POTION, _alloc = make_channel_allocator()
_OFF_POTION_NAME = _alloc("name", len(_IDX_OF_POTION_NAME))
_OFF_POTION_RARITY = _alloc("rarity", len(_IDX_OF_POTION_RARITY))
_OFF_POTION_REQUIRES_TARGET = _alloc("requires_target")
_OFF_POTION_COMBAT_ONLY = _alloc("combat_only")
_OFF_POTION_DOUBLED = _alloc("doubled")
_OFF_POTION_USABLE = _alloc("usable")

ENCODING_DIM_POTION = sum(w for _, w, _ in _CHANNEL_LAYOUT_POTION)

# Most nonzero columns a Potion row holds: one per channel, each a one-hot or a scalar
ENCODING_DIM_POTION_SPARSE = sum(nonzeros for _, _, nonzeros in _CHANNEL_LAYOUT_POTION)

# Each tagged Potion's Tags, by name: Sacred Bark's variant keeps them
_TAGS_OF_POTION_NAME: dict[PotionName, tuple[Tag, ...]] = {
    PotionName.Cunning: (Tag.NINJA,),
    PotionName.GamblersBrew: (Tag.DISCARD,),
    PotionName.Poison: (Tag.POISON,),
}


def encode_potion_into(
    potion: Potion,
    usable: bool,
    gold: int,
    outgoing: Outgoing | None,
    np_own: np.ndarray,
    np_shared: np.ndarray,
) -> None:
    """Write a Potion's token: its own columns, then its price, outgoing and Tags.

    Every input besides the Potion is in the Potion's record key (`get_record_key_potion`), so a
    new input goes in the key too.

    Parameters
    ----------
    potion : Potion
        The Potion.
    usable : bool
        Whether the policy can drink it: the engine's `Potion.usable` with the masks folded in.
    gold : int
        The Character's gold, which its price is read against.
    outgoing : Outgoing | None
        What drinking it would take off each slot's Monster (`project_outgoing_potion`); None
        when it deals no damage or is out of the belt.
    np_own : np.ndarray
        (ENCODING_DIM_POTION,) float32. The Potion's own range of its token row, written in place.
    np_shared : np.ndarray
        (ENCODING_DIM_SHARED,) float32. The token's shared block, written in place.
    """
    np_own[_OFF_POTION_NAME + _IDX_OF_POTION_NAME[potion.name]] = 1.0
    np_own[_OFF_POTION_RARITY + _IDX_OF_POTION_RARITY[potion.rarity]] = 1.0
    np_own[_OFF_POTION_REQUIRES_TARGET] = float(potion.requires_target)
    np_own[_OFF_POTION_COMBAT_ONLY] = float(potion.combat_only)
    np_own[_OFF_POTION_DOUBLED] = float(potion.doubled)
    np_own[_OFF_POTION_USABLE] = float(usable)

    # Shop price
    encode_shared_price_into(potion.price, gold, np_shared)

    # Outgoing. Shared w/ Cards and Monsters
    if outgoing is not None:
        for slot, outgoing_slot in enumerate(outgoing):
            if outgoing_slot is not None:
                health_lost, is_lethal, is_trigger_fired = outgoing_slot
                encode_shared_outgoing_into(
                    slot, health_lost, is_lethal, is_trigger_fired, np_shared
                )

    # Tags. Shared w/ Cards and Relics
    encode_shared_tag_into(_TAGS_OF_POTION_NAME.get(potion.name, ()), np_shared)


def get_record_key_potion(
    potion: Potion, usable: bool, gold: int, outgoing: Outgoing | None
) -> RecordKeyPotion:
    """Make a Potion's record key: its identity_hash and everything else its row reads.

    Parameters
    ----------
    potion : Potion
        The Potion.
    usable : bool
        Whether the policy can drink it: the engine's `Potion.usable` with the masks folded in.
    gold : int
        The Character's gold, which its price is read against.
    outgoing : Outgoing | None
        What drinking it would take off each slot's Monster (`project_outgoing_potion`); None
        when it deals no damage or is out of the belt.

    Returns
    -------
    RecordKeyPotion
        Its identity_hash, whether the policy can drink it, the gold when it has a price, and what
        drinking it would take off each slot's Monster.
    """
    return (potion.identity_hash, usable, get_record_key_price(potion.price, gold), outgoing)


def project_outgoing_potion(game_state: GameState) -> dict[int, Outgoing]:
    """Return what drinking each belt Potion now would take off each slot's Monster.

    Its hits are its `EffectDamageDeal`s that reach a Monster (Sacred Bark's doubling is in their
    amounts), not a Card's hits: no Strength, Weak, Vulnerable or The Boot changes them. Intangible
    clamps each, block takes them first, and Invincible caps the HP lost at what it has left this
    turn. An area Potion's values hold for every slot at once, a targeted one's for aiming it at
    each slot. It fires a Monster's HP trigger (`get_health_to_trigger`) when its HP lost reaches
    it and the Monster lives.

    Not counted: Sadistic Nature's hit for a debuff a Potion lands, what a death sets off (Corpse
    Explosion), and the work a drink at an open selection waits behind (a halted play's sweeps,
    Choke's HP loss, Curl Up's or Malleable's block).

    Parameters
    ----------
    game_state : GameState
        The state to read.

    Returns
    -------
    dict[int, Outgoing]
        Each belt Potion's (HP lost, lethal, trigger fired) against each slot, by the Potion's id,
        for those with such a hit; None at the slots with no Monster or a half-dead one. Empty
        outside Combat.
    """
    if game_state.combat is None:
        return {}

    # A half-dead Monster takes nothing
    monsters = [monster for monster in get_monster_entities(game_state) if not monster.half_dead]
    stacks_of_monster = {
        monster.id: get_stacks_of_modifier_kind(monster.modifiers) for monster in monsters
    }

    outgoing_of_potion: dict[int, Outgoing] = {}
    for potion in get_entities(game_state, game_state.id_potions, Potion):
        damages = [
            effect.amount
            for effect in potion.effects
            if isinstance(effect, EffectDamageDeal) and reaches_monster(effect.target)
        ]
        if not damages:
            continue

        outgoing: list[tuple[int, bool, bool] | None] = [None] * MAX_MONSTERS
        for monster in monsters:
            combatant_monster = make_combatant(
                EntityKind.MONSTER, monster.health, monster.block, stacks_of_monster[monster.id]
            )
            for damage in damages:
                deal_damage(combatant_monster, damage, None)
            outgoing[monster.slot] = get_outgoing_slot(
                combatant_monster, monster, stacks_of_monster[monster.id]
            )
        outgoing_of_potion[potion.id] = tuple(outgoing)

    return outgoing_of_potion
