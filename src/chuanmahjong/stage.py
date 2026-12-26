"""Round-stage classification and tempered late-game hand-shape priors."""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import IntEnum

from .hand import steps_to_ready
from .rules import GameState
from .tiles import to_counts


class RoundStage(IntEnum):
    EARLY = 0
    MIDDLE = 1
    LATE = 2
    ENDGAME = 3


@dataclass(frozen=True)
class StageAssessment:
    stage: RoundStage
    wall_ratio: float
    progress: float


def assess_stage(state: GameState) -> StageAssessment:
    initial_wall = 108 - (14 + 13 * (state.player_count - 1))
    wall_ratio = state.wall_remaining / initial_wall if initial_wall else 0.0
    if wall_ratio > 0.64:
        stage = RoundStage.EARLY
    elif wall_ratio > 0.29:
        stage = RoundStage.MIDDLE
    elif wall_ratio > 0.12:
        stage = RoundStage.LATE
    else:
        stage = RoundStage.ENDGAME
    return StageAssessment(stage, wall_ratio, 1.0 - wall_ratio)


class StagePriorModel:
    """Soft survival/shape prior; coefficients are intentionally conservative."""

    coefficients = {
        RoundStage.EARLY: 0.0,
        RoundStage.MIDDLE: 0.08,
        RoundStage.LATE: 0.18,
        RoundStage.ENDGAME: 0.28,
    }

    def hand_shape_score(self, hand: list[int], open_melds: int) -> float:
        counts = to_counts(hand)
        distance = steps_to_ready(hand, open_melds)
        pairs = sum(1 for count in counts if count >= 2)
        triplets = sum(count // 3 for count in counts)
        connected = 0
        gapped = 0
        for suit_start in (0, 9, 18):
            for rank in range(9):
                tile = suit_start + rank
                if not counts[tile]:
                    continue
                if rank <= 7 and counts[tile + 1]:
                    connected += 1
                if rank <= 6 and counts[tile + 2]:
                    gapped += 1
        return (
            -0.85 * max(-1, distance)
            + 0.22 * pairs
            + 0.32 * triplets
            + 0.14 * connected
            + 0.07 * gapped
            + 0.35 * open_melds
        )

    def likelihood(self, hand: list[int], open_melds: int, stage: RoundStage) -> float:
        coefficient = self.coefficients[stage]
        return math.exp(coefficient * self.hand_shape_score(hand, open_melds))
