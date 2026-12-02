"""The soft ascension curriculum.

Games play at the levels around a position ascension_current, which advances on the eval
battery's wins at those same levels. Once it reaches ascension_max, the share of training games
that start from Pandora's Box falls to 0.
"""

import math
from dataclasses import dataclass

from src.rl.types import RunState


@dataclass
class AscensionCurriculum:
    """Where ascension_current starts, where it stops, and what it takes to advance it.

    Once it stops, the share of training games that start from Pandora's Box falls from
    pandora_share to 0 over num_iterations_pandora_taper iterations.
    """

    ascension_start: float
    ascension_max: int
    promote_win_rate: float
    promote_streak: int
    curriculum_step: float
    pandora_share: float
    num_iterations_pandora_taper: int


def ascensions(ascension_current: float, num_envs: int) -> list[int]:
    """Return the ascension of each of `num_envs` games under ascension_current.

    The first round(frac(ascension_current)*num_envs) games play the frontier level
    ceil(ascension_current), the rest floor(ascension_current). step_curriculum caps
    ascension_current at ascension_max, so no game passes it.

    Parameters
    ----------
    ascension_current : float
        The soft-curriculum position.
    num_envs : int
        The number of games the levels spread over.

    Returns
    -------
    list[int]
        Each game's ascension.
    """
    base = math.floor(ascension_current)
    n_frontier = round((ascension_current - base) * num_envs)

    return [base + 1] * n_frontier + [base] * (num_envs - n_frontier)


def step_curriculum(
    run_state: RunState,
    win_rate_eval: float,
    ascension_current_eval: float,
    curriculum: AscensionCurriculum,
) -> None:
    """Advance the soft-curriculum position on sustained eval wins at it.

    Batteries played at an earlier position are skipped entirely (neither count nor reset the
    streak); a below-threshold result resets it; `promote_streak` consecutive passes graduate
    another `curriculum_step` fraction of envs. The position ascension_current is capped at
    ascension_max.

    Parameters
    ----------
    run_state : RunState
        The run's progress; its ascension_current and streak are updated in place.
    win_rate_eval : float
        The battery's win rate.
    ascension_current_eval : float
        The position the battery played at.
    curriculum : AscensionCurriculum
        The win rate a pass needs, the streak that promotes, the step and the highest level.
    """
    if ascension_current_eval != run_state.ascension_current:
        return
    if win_rate_eval < curriculum.promote_win_rate:
        run_state.streak = 0

        return
    run_state.streak += 1
    if run_state.streak < curriculum.promote_streak:
        return
    run_state.ascension_current = min(
        run_state.ascension_current + curriculum.curriculum_step, float(curriculum.ascension_max)
    )
    run_state.streak = 0


def get_pandora_share_current(run_state: RunState, curriculum: AscensionCurriculum) -> float:
    """Return the share of training games that start from Pandora's Box.

    It falls linearly from pandora_share to exactly 0 over the first num_iterations_pandora_taper
    iterations in a row at ascension_max, and stays 0 while ascension_current stays there.

    Parameters
    ----------
    run_state : RunState
        The run's progress: its iterations at ascension_max in a row so far.
    curriculum : AscensionCurriculum
        The share before the taper and the taper's length.

    Returns
    -------
    float
        The share, between pandora_share and 0.
    """
    return curriculum.pandora_share * max(
        0.0, 1.0 - run_state.num_iterations_ascension_max / curriculum.num_iterations_pandora_taper
    )


def step_pandora_taper(run_state: RunState, curriculum: AscensionCurriculum) -> None:
    """Count the iterations in a row that end with ascension_current at its max.

    An iteration that ends below the max sets the count, and the Pandora taper with it, back to 0.

    Parameters
    ----------
    run_state : RunState
        The run's progress; its num_iterations_ascension_max is updated in place.
    curriculum : AscensionCurriculum
        The highest level.
    """
    if run_state.ascension_current < curriculum.ascension_max:
        run_state.num_iterations_ascension_max = 0
    else:
        run_state.num_iterations_ascension_max += 1
