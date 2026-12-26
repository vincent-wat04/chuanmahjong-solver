"""Probabilistic opponent hand-layout model for insertion and discard positions."""

from __future__ import annotations

import itertools
import math

from .tiles import tile_rank, tile_suit

LAYOUT_HYPOTHESES = tuple(
    f"{''.join(order)}:{direction}"
    for order in itertools.permutations("mps")
    for direction in ("asc", "desc")
) + ("random",)


class LayoutPosteriorModel:
    def __init__(self, *, evidence_power: float = 0.08, position_scale: float = 1.35):
        self.evidence_power = evidence_power
        self.position_scale = position_scale

    @staticmethod
    def initial() -> dict[str, float]:
        probability = 1.0 / len(LAYOUT_HYPOTHESES)
        return {hypothesis: probability for hypothesis in LAYOUT_HYPOTHESES}

    def insertion_update(
        self,
        prior: dict[str, float],
        hand_before: list[int],
        drawn_tile: int,
        insertion: str | int,
    ) -> tuple[float, dict[str, float]]:
        gap = self._parse_position(insertion, prefix="g")
        positions = len(hand_before) + 1
        likelihoods: dict[str, float] = {}
        for hypothesis in LAYOUT_HYPOTHESES:
            if hypothesis == "random":
                likelihoods[hypothesis] = 1.0 / positions
                continue
            ordered = self._ordered(hand_before + [drawn_tile], hypothesis)
            possible = [index for index, tile in enumerate(ordered) if tile == drawn_tile]
            distance = min(abs(gap - index) for index in possible)
            likelihoods[hypothesis] = self._position_likelihood(distance, positions)
        return self._update(prior, likelihoods)

    def discard_update(
        self,
        prior: dict[str, float],
        hand: list[int],
        discarded_tile: int,
        slot: int,
    ) -> tuple[float, dict[str, float]]:
        zero_based = max(0, slot - 1)
        positions = max(1, len(hand))
        likelihoods: dict[str, float] = {}
        for hypothesis in LAYOUT_HYPOTHESES:
            if hypothesis == "random":
                likelihoods[hypothesis] = 1.0 / positions
                continue
            ordered = self._ordered(hand, hypothesis)
            possible = [index for index, tile in enumerate(ordered) if tile == discarded_tile]
            if not possible:
                likelihoods[hypothesis] = 1e-9
                continue
            distance = min(abs(zero_based - index) for index in possible)
            likelihoods[hypothesis] = self._position_likelihood(distance, positions)
        return self._update(prior, likelihoods)

    def _update(
        self,
        prior: dict[str, float],
        likelihoods: dict[str, float],
    ) -> tuple[float, dict[str, float]]:
        tempered = {
            hypothesis: max(1e-12, likelihoods[hypothesis]) ** self.evidence_power
            for hypothesis in LAYOUT_HYPOTHESES
        }
        joint = {
            hypothesis: prior.get(hypothesis, 0.0) * tempered[hypothesis]
            for hypothesis in LAYOUT_HYPOTHESES
        }
        marginal = sum(joint.values())
        if marginal <= 0:
            return 1e-12, self.initial()
        return marginal, {
            hypothesis: value / marginal
            for hypothesis, value in joint.items()
        }

    def _position_likelihood(self, distance: int, positions: int) -> float:
        structured = math.exp(-distance / self.position_scale)
        return 0.88 * structured + 0.12 / positions

    @staticmethod
    def _parse_position(value: str | int, *, prefix: str) -> int:
        if isinstance(value, int):
            return max(0, value)
        normalized = value.lower().strip()
        if normalized.startswith(prefix):
            normalized = normalized[len(prefix):]
        return max(0, int(normalized))

    @staticmethod
    def _ordered(hand: list[int], hypothesis: str) -> list[int]:
        order, direction = hypothesis.split(":", 1)
        suit_order = {suit: index for index, suit in enumerate(order)}
        rank_sign = 1 if direction == "asc" else -1
        return sorted(
            hand,
            key=lambda tile: (suit_order[tile_suit(tile)], rank_sign * tile_rank(tile)),
        )
