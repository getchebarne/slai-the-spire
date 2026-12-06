from enum import IntEnum

import numpy as np
from slai import BOMB_FUSE_TURNS
from slai import MAX_SIZE_CARD_PILE_HAND
from slai import CandidatePool
from slai import ChestKind
from slai import GameState
from slai import SelectionKindInput
from slai import SelectionKindInputUpTo

from src.rl.constants import SCALE_HEALTH
from src.rl.encoding.effect import catalog_effect_templates
from src.rl.encoding.effect import get_target_rule
from src.rl.encoding.layout import make_channel_allocator
from src.rl.encoding.scalars import get_linear_norm


class Focus(IntEnum):
    REWARD = 0
    COMBAT = 1
    SHOP = 2
    CHEST = 3
    REST_SITE = 4
    EVENT = 5
    MAP = 6


def derive_focus(game_state: GameState) -> Focus:
    """Return the context the state's decision belongs to.

    Parameters
    ----------
    game_state : GameState
        The state to read.

    Returns
    -------
    Focus
        The first open context in priority order (Reward, Combat, Shop, Chest, Rest Site, Event),
        else MAP.
    """
    if game_state.reward is not None:
        return Focus.REWARD
    if game_state.combat is not None:
        return Focus.COMBAT
    if game_state.shop is not None:
        return Focus.SHOP
    if game_state.chest is not None:
        return Focus.CHEST
    if game_state.rest_site is not None:
        return Focus.REST_SITE
    if game_state.event is not None:
        return Focus.EVENT

    return Focus.MAP


_CHANNEL_LAYOUT_FOCUS, _alloc = make_channel_allocator()
_OFF_FOCUS_KIND = _alloc("kind", len(Focus))
_OFF_FOCUS_PENDING_COUNT = _alloc("pending_count")
_OFF_FOCUS_PENDING_SKIPPABLE = _alloc("pending_skippable")
_OFF_FOCUS_BOMB_DAMAGE_DUE = _alloc("bomb_damage_due", BOMB_FUSE_TURNS)
_OFF_FOCUS_CHEST_KIND = _alloc("chest_kind", len(ChestKind.members()))
_OFF_FOCUS_CHEST_OPENED = _alloc("chest_opened")
_OFF_FOCUS_REST_CONSUMED = _alloc("rest_consumed")
_OFF_FOCUS_PRESENCE = _alloc("presence", 6)

ENCODING_DIM_FOCUS = sum(w for _, w, _ in _CHANNEL_LAYOUT_FOCUS)

# Every pool the engine can halt over
_INPUT_POOLS = {
    CandidatePool.CardPileHand,
    CandidatePool.CardPileDeck,
    CandidatePool.CardPileDiscover,
    CandidatePool.CardPileDraw,
    CandidatePool.CardPileDiscard,
    CandidatePool.CardPileEventRoll,
    CandidatePool.RelicEventRoll,
}


def encode_focus_into(game_state: GameState, np_out: np.ndarray) -> None:
    """Write the Focus, the pending selection, Bombs, the Chest and Rest Site, and open contexts.

    Parameters
    ----------
    game_state : GameState
        The state to encode.
    np_out : np.ndarray
        (ENCODING_DIM_FOCUS,) float32. The context row's Focus range, written in place.
    """
    combat = game_state.combat
    chest = game_state.chest
    rest_site = game_state.rest_site
    pending = game_state.effect_pending

    np_out[_OFF_FOCUS_KIND + derive_focus(game_state)] = 1.0

    # Pending input
    target_rule = None if pending is None else get_target_rule(pending)
    if pending is not None and target_rule is not None:
        selection_kind = target_rule.selection_kind
        if isinstance(selection_kind, (SelectionKindInput, SelectionKindInputUpTo)):
            if target_rule.candidate_pool not in _INPUT_POOLS:
                raise ValueError(
                    f"Input selection from unexpected pool {target_rule.candidate_pool}"
                    f" (pending {type(pending.effect_kind).__name__})"
                )

            np_out[_OFF_FOCUS_PENDING_COUNT] = selection_kind.count / MAX_SIZE_CARD_PILE_HAND
            if isinstance(selection_kind, SelectionKindInputUpTo):
                np_out[_OFF_FOCUS_PENDING_SKIPPABLE] = 1.0

    if combat is not None:
        # Bombs
        for turns_left, damage, _ in combat.bombs:
            np_out[_OFF_FOCUS_BOMB_DAMAGE_DUE + turns_left - 1] += damage

        np_out_bomb_damage_due = np_out[
            _OFF_FOCUS_BOMB_DAMAGE_DUE : _OFF_FOCUS_BOMB_DAMAGE_DUE + BOMB_FUSE_TURNS
        ]
        np_out_bomb_damage_due[:] = [
            get_linear_norm(bomb_damage_due, SCALE_HEALTH)
            for bomb_damage_due in np_out_bomb_damage_due
        ]

    if chest is not None:
        np_out[_OFF_FOCUS_CHEST_KIND + int(chest.chest_kind)] = 1.0
        np_out[_OFF_FOCUS_CHEST_OPENED] = float(chest.chest_opened)

    if rest_site is not None:
        np_out[_OFF_FOCUS_REST_CONSUMED] = float(rest_site.consumed)

    # Context-presence bits: the Focus OHE alone can't express overlays
    for idx_context, context in enumerate(
        (combat, game_state.reward, game_state.shop, game_state.event, rest_site, chest)
    ):
        if context is not None:
            np_out[_OFF_FOCUS_PRESENCE + idx_context] = 1.0


def _check_tables() -> None:
    """Check the input pools cover exactly the pools the catalog's halts select from."""
    halting: set[CandidatePool] = set()
    for effect_template in catalog_effect_templates():
        target_rule = effect_template.target_rule
        if target_rule is None:
            continue
        if isinstance(target_rule.selection_kind, (SelectionKindInput, SelectionKindInputUpTo)):
            halting.add(target_rule.candidate_pool)
    if _INPUT_POOLS != halting:
        raise RuntimeError(
            "Halting-pool tables drifted: _INPUT_POOLS and the catalog's halting pools "
            f"differ on {_INPUT_POOLS ^ halting}"
        )


_check_tables()
