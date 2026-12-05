"""The shared block, the run of columns that ends every token row (health/block, price, stasis
slot, outgoing, Tags): its layout, the single writer of each range, and a price's part of a
record key.
"""

from collections.abc import Iterable

import numpy as np
from slai import MAX_MONSTERS

from src.rl.constants import MAX_SCALED
from src.rl.constants import SCALE_HEALTH
from src.rl.encoding.health_block import ENCODING_DIM_HEALTH_BLOCK
from src.rl.encoding.health_block import encode_health_block_into
from src.rl.encoding.layout import make_channel_allocator
from src.rl.encoding.scalars import encode_piecewise_into
from src.rl.encoding.scalars import get_linear_norm
from src.rl.encoding.scalars import get_piecewise_dim
from src.rl.encoding.shop import ENCODING_DIM_PRICE
from src.rl.encoding.shop import encode_price_into
from src.rl.types import Tag


# The stasis slot columns: a one-hot over the Monsters' roster posts (Monster.slot)
_ENCODING_DIM_STASIS_SLOT = MAX_MONSTERS
ENCODING_DIM_STASIS_SLOT_SPARSE = 1

# The outgoing columns: what a Card play or a Potion would take off each slot's Monster
_OUTGOING_HEALTH_LOST_MAX = int(MAX_SCALED * SCALE_HEALTH)  # Where its scalar clips
_OUTGOING_LINEAR_SQRT_THRESHOLD = 25
_OUTGOING_DIM = get_piecewise_dim(0, _OUTGOING_HEALTH_LOST_MAX, _OUTGOING_LINEAR_SQRT_THRESHOLD)
_OUTGOING_OHE_DIM = MAX_MONSTERS * _OUTGOING_DIM

# Most nonzero outgoing columns a row holds: a slot's scalar, two knots, a lethal or trigger flag
ENCODING_DIM_OUTGOING_CARD_SPARSE = 4 * MAX_MONSTERS

# A Monster's own slot holds both flags when one hand Card kills it and another fires its trigger
ENCODING_DIM_OUTGOING_MONSTER_SPARSE = 5

# The Tag columns: a Multi-Hot over the Tags
_ENCODING_DIM_TAG = len(Tag)
ENCODING_DIM_TAG_SPARSE = _ENCODING_DIM_TAG

_CHANNEL_LAYOUT_SHARED, _alloc = make_channel_allocator()
OFF_SHARED_HEALTH_BLOCK = _alloc("health_block", ENCODING_DIM_HEALTH_BLOCK)
OFF_SHARED_PRICE = _alloc("price", ENCODING_DIM_PRICE)
OFF_SHARED_STASIS_SLOT = _alloc("stasis_slot", _ENCODING_DIM_STASIS_SLOT)
OFF_SHARED_OUTGOING_HEALTH_LOST = _alloc("outgoing_health_lost", MAX_MONSTERS, MAX_MONSTERS)
_OFF_SHARED_OUTGOING_HEALTH_LOST_OHE = _alloc("outgoing_health_lost_ohe", _OUTGOING_OHE_DIM)
_OFF_SHARED_OUTGOING_IS_LETHAL = _alloc("outgoing_is_lethal", MAX_MONSTERS, MAX_MONSTERS)
_OFF_SHARED_OUTGOING_IS_TRIGGER_FIRED = _alloc("outgoing_is_trigger_fired", MAX_MONSTERS)
OFF_SHARED_TAG = _alloc("tag", _ENCODING_DIM_TAG, ENCODING_DIM_TAG_SPARSE)

ENCODING_DIM_SHARED = sum(w for _, w, _ in _CHANNEL_LAYOUT_SHARED)


def encode_shared_health_block_into(health: int, block: int, np_shared: np.ndarray) -> None:
    """Write a combatant's health and block at the shared block's health/block columns.

    Parameters
    ----------
    health : int
        The combatant's health.
    block : int
        The combatant's block.
    np_shared : np.ndarray
        (ENCODING_DIM_SHARED,) float32. The token's shared block, written in place.
    """
    encode_health_block_into(
        health,
        block,
        np_shared[OFF_SHARED_HEALTH_BLOCK : OFF_SHARED_HEALTH_BLOCK + ENCODING_DIM_HEALTH_BLOCK],
    )


def encode_shared_price_into(price: int | None, gold: int, np_shared: np.ndarray) -> None:
    """Write a Shop token's price at the shared block's price columns.

    Parameters
    ----------
    price : int | None
        Its price; None out of the Shop: nothing is written.
    gold : int
        The Character's gold, which its price is read against.
    np_shared : np.ndarray
        (ENCODING_DIM_SHARED,) float32. The token's shared block, written in place.
    """
    if price is not None:
        encode_price_into(
            price, gold, np_shared[OFF_SHARED_PRICE : OFF_SHARED_PRICE + ENCODING_DIM_PRICE]
        )


def encode_shared_stasis_slot_into(slot: int, np_shared: np.ndarray) -> None:
    """Write a Monster's slot, one-hot, at the shared block's stasis slot columns.

    Parameters
    ----------
    slot : int
        The slot of the token's Monster, or of the Monster holding the token's Card in stasis.
    np_shared : np.ndarray
        (ENCODING_DIM_SHARED,) float32. The token's shared block, written in place.
    """
    np_shared[OFF_SHARED_STASIS_SLOT + slot] = 1.0


def encode_shared_outgoing_into(
    slot: int, health_lost: int, is_lethal: bool, is_trigger_fired: bool, np_shared: np.ndarray
) -> None:
    """Write what a Card play or a Potion would take off a slot's Monster at its outgoing columns.

    Parameters
    ----------
    slot : int
        The slot of a Monster the token's Card or Potion would land on, or of the token's Monster.
    health_lost : int
        The HP the token's Card or Potion would take off that Monster, or the most one playable
        hand Card would take off the token's Monster.
    is_lethal : bool
        Whether the token's Card or Potion would kill that Monster, or whether one playable hand
        Card would kill the token's Monster.
    is_trigger_fired : bool
        Whether the token's Card or Potion would fire that Monster's HP trigger and leave it alive,
        or whether one playable hand Card would fire the token's Monster's.
    np_shared : np.ndarray
        (ENCODING_DIM_SHARED,) float32. The token's shared block, written in place.
    """
    np_shared[OFF_SHARED_OUTGOING_HEALTH_LOST + slot] = get_linear_norm(health_lost, SCALE_HEALTH)
    encode_piecewise_into(
        health_lost,
        0,
        _OUTGOING_HEALTH_LOST_MAX,
        _OUTGOING_LINEAR_SQRT_THRESHOLD,
        np_shared[_OFF_SHARED_OUTGOING_HEALTH_LOST_OHE + slot * _OUTGOING_DIM :][:_OUTGOING_DIM],
    )
    np_shared[_OFF_SHARED_OUTGOING_IS_LETHAL + slot] = float(is_lethal)
    np_shared[_OFF_SHARED_OUTGOING_IS_TRIGGER_FIRED + slot] = float(is_trigger_fired)


def encode_shared_tag_into(tags: Iterable[Tag], np_shared: np.ndarray) -> None:
    """Write a Card's, Relic's or Potion's Tags, multi-hot, at the shared block's Tag columns.

    Parameters
    ----------
    tags : Iterable[Tag]
        Its Tags.
    np_shared : np.ndarray
        (ENCODING_DIM_SHARED,) float32. The token's shared block, written in place.
    """
    for tag in tags:
        np_shared[OFF_SHARED_TAG + tag] = 1.0


def get_record_key_price(price: int | None, gold: int) -> int | None:
    """The gold a Card's, Relic's or Potion's row reads: only a price reads it.

    Parameters
    ----------
    price : int | None
        Its price; None out of the Shop.
    gold : int
        The Character's gold.

    Returns
    -------
    int | None
        The gold when it has a price, None otherwise.
    """
    return None if price is None else gold
