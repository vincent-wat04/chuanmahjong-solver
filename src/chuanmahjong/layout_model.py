"""Configurable ordered-hand, layout, and temporal position inference."""

from __future__ import annotations

import itertools
import math
import random
from collections import Counter
from dataclasses import dataclass
from enum import Enum
from typing import Any

from .tiles import from_counts, tile_rank, tile_suit, to_counts


class PositionMode(str, Enum):
    NONE = "none"
    WEAK = "weak"
    STRONG = "strong"


@dataclass(frozen=True)
class PositionSettings:
    mode: PositionMode
    layout_evidence_power: float
    temporal_evidence_power: float
    ordered_match_probability: float
    observation_error_probability: float
    random_layout_prior: float

    @classmethod
    def for_mode(cls, mode: PositionMode | str) -> "PositionSettings":
        mode = PositionMode(mode)
        if mode == PositionMode.NONE:
            return cls(mode, 0.0, 0.0, 0.0, 1.0, 1.0)
        if mode == PositionMode.WEAK:
            return cls(mode, 0.08, 0.05, 0.72, 0.20, 0.20)
        return cls(mode, 0.20, 0.12, 0.85, 0.10, 0.15)


STRICT_LAYOUTS = tuple(
    f"{''.join(order)}:{direction}"
    for order in itertools.permutations("mps")
    for direction in ("asc", "desc")
)
GROUPED_LAYOUTS = tuple(
    f"grouped:{''.join(order)}"
    for order in itertools.permutations("mps")
)
LAYOUT_HYPOTHESES = STRICT_LAYOUTS + GROUPED_LAYOUTS + ("random",)


class LayoutPosteriorModel:
    def __init__(
        self,
        *,
        mode: PositionMode | str = PositionMode.WEAK,
        settings: PositionSettings | None = None,
        evidence_power: float | None = None,
        position_scale: float = 1.35,
    ):
        selected = settings or PositionSettings.for_mode(mode)
        if evidence_power is not None:
            selected = PositionSettings(
                selected.mode,
                evidence_power,
                selected.temporal_evidence_power,
                selected.ordered_match_probability,
                selected.observation_error_probability,
                selected.random_layout_prior,
            )
        self.settings = selected
        self.evidence_power = self.settings.layout_evidence_power
        self.position_scale = position_scale

    def initial(self) -> dict[str, float]:
        random_prior = self.settings.random_layout_prior
        structured = (1 - random_prior) / (len(LAYOUT_HYPOTHESES) - 1)
        return {
            hypothesis: random_prior if hypothesis == "random" else structured
            for hypothesis in LAYOUT_HYPOTHESES
        }

    def sample_style(self, probabilities: dict[str, float], rng: random.Random) -> str:
        return rng.choices(
            list(probabilities),
            weights=list(probabilities.values()),
            k=1,
        )[0]

    def initial_row(self, hand: list[int], style: str, rng: random.Random) -> list[int]:
        if style == "random":
            row = hand.copy()
            rng.shuffle(row)
            return row
        return self._ordered(hand.copy(), style)

    def insertion_update(
        self,
        prior: dict[str, float],
        hand_before: list[int],
        drawn_tile: int,
        insertion: str | int,
    ) -> tuple[float, dict[str, float]]:
        if self.settings.mode == PositionMode.NONE:
            return 1.0, prior
        gap = self._parse_position(insertion, prefix="g")
        positions = len(hand_before) + 1
        likelihoods: dict[str, float] = {}
        for hypothesis in LAYOUT_HYPOTHESES:
            possible = self.expected_insertion_gaps(hand_before, drawn_tile, hypothesis)
            distance = min(abs(gap - index) for index in possible)
            likelihoods[hypothesis] = self._position_likelihood(distance, positions, hypothesis)
        return self._update(prior, likelihoods)

    def discard_update(
        self,
        prior: dict[str, float],
        hand: list[int],
        discarded_tile: int,
        slot: int,
    ) -> tuple[float, dict[str, float]]:
        if self.settings.mode == PositionMode.NONE:
            return 1.0, prior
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
                likelihoods[hypothesis] = self.settings.observation_error_probability / positions
                continue
            distance = min(abs(zero_based - index) for index in possible)
            likelihoods[hypothesis] = self._position_likelihood(distance, positions, hypothesis)
        return self._update(prior, likelihoods)

    def ordered_discard_likelihood(
        self,
        row: list[int],
        discarded_tile: int,
        slot: int,
    ) -> tuple[float, int]:
        """Return noisy exact-row likelihood and the repaired removal index."""
        positions = max(1, len(row))
        observed_index = max(0, min(len(row) - 1, slot - 1))
        if row and row[observed_index] == discarded_tile:
            return self.settings.ordered_match_probability, observed_index
        candidates = [index for index, tile in enumerate(row) if tile == discarded_tile]
        if not candidates:
            return self.settings.observation_error_probability / positions, observed_index
        repaired = min(candidates, key=lambda index: abs(index - observed_index))
        distance = abs(repaired - observed_index)
        likelihood = self.settings.observation_error_probability * math.exp(-distance)
        return max(1e-6, likelihood), repaired

    def replay_history(
        self,
        current_hand: list[int],
        history: list[dict[str, Any]],
        style: str,
        rng: random.Random,
    ) -> tuple[list[int], float]:
        """Rebuild an ordered row by reversing counts then replaying every position event."""
        counts = list(to_counts(current_hand))
        for event in reversed(history):
            if event["type"] == "draw":
                counts[event["tile"]] -= 1
            elif event["type"] == "discard":
                counts[event["tile"]] += 1
            elif event["type"] == "remove":
                counts[event["tile"]] += event["amount"]
            if any(count < 0 or count > 4 for count in counts):
                return current_hand.copy(), 1e-12
        row = self.initial_row(from_counts(counts), style, rng)
        likelihood = 1.0
        for event in history:
            if event["type"] == "draw":
                gap = event.get("gap")
                if gap is None:
                    gap = self.expected_insertion_gaps(row, event["tile"], style)[0]
                gap = max(0, min(len(row), gap))
                expected = self.expected_insertion_gaps(row, event["tile"], style)
                distance = min(abs(gap - candidate) for candidate in expected)
                likelihood *= self._position_likelihood(distance, len(row) + 1, style)
                row.insert(gap, event["tile"])
            elif event["type"] == "discard":
                slot = event.get("slot")
                if slot is None:
                    candidates = [index for index, tile in enumerate(row) if tile == event["tile"]]
                    if not candidates:
                        return current_hand.copy(), 1e-12
                    removal = candidates[0]
                else:
                    event_likelihood, removal = self.ordered_discard_likelihood(
                        row, event["tile"], slot
                    )
                    likelihood *= event_likelihood
                if not row or removal >= len(row):
                    return current_hand.copy(), 1e-12
                row.pop(removal)
            elif event["type"] == "remove":
                for _ in range(event["amount"]):
                    candidates = [index for index, tile in enumerate(row) if tile == event["tile"]]
                    if not candidates:
                        return current_hand.copy(), 1e-12
                    row.pop(candidates[0])
        if Counter(row) != Counter(current_hand):
            return current_hand.copy(), 1e-12
        return row, max(1e-300, likelihood)

    def suit_zone_probabilities(self, rows: list[list[int]]) -> list[dict[str, float]]:
        if not rows:
            return []
        width = max(len(row) for row in rows)
        result: list[dict[str, float]] = []
        for slot in range(width):
            counts = {suit: 0 for suit in "mps"}
            total = 0
            for row in rows:
                if slot >= len(row):
                    continue
                counts[tile_suit(row[slot])] += 1
                total += 1
            result.append({suit: counts[suit] / total if total else 0.0 for suit in "mps"})
        return result

    def expected_insertion_gaps(
        self,
        hand: list[int],
        tile: int,
        hypothesis: str,
    ) -> list[int]:
        if hypothesis == "random":
            return list(range(len(hand) + 1))
        if hypothesis.startswith("grouped:"):
            order = hypothesis.split(":", 1)[1]
            suit_order = {suit: index for index, suit in enumerate(order)}
            scores = []
            for gap in range(len(hand) + 1):
                score = 0.0
                for neighbor_index in (gap - 1, gap):
                    if not 0 <= neighbor_index < len(hand):
                        continue
                    neighbor = hand[neighbor_index]
                    if tile_suit(neighbor) == tile_suit(tile):
                        score += 2.0
                        difference = abs(tile_rank(neighbor) - tile_rank(tile))
                        if difference == 0:
                            score += 3.0
                        elif difference <= 2:
                            score += 2.0
                    else:
                        score -= abs(
                            suit_order[tile_suit(neighbor)] - suit_order[tile_suit(tile)]
                        )
                scores.append(score)
            peak = max(scores)
            return [index for index, score in enumerate(scores) if score == peak]
        ordered = self._ordered(hand + [tile], hypothesis)
        return [index for index, value in enumerate(ordered) if value == tile]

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

    def _position_likelihood(self, distance: int, positions: int, hypothesis: str) -> float:
        if hypothesis == "random":
            return 1.0 / positions
        structured = math.exp(-distance / self.position_scale)
        error = self.settings.observation_error_probability / positions
        return self.settings.ordered_match_probability * structured + error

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
        if hypothesis == "random":
            return hand.copy()
        if hypothesis.startswith("grouped:"):
            order = hypothesis.split(":", 1)[1]
            suit_order = {suit: index for index, suit in enumerate(order)}
            # Stable suit zones with local adjacency grouping inside each zone.
            return sorted(
                hand,
                key=lambda tile: (
                    suit_order[tile_suit(tile)],
                    tile_rank(tile) // 3,
                    tile_rank(tile),
                ),
            )
        order, direction = hypothesis.split(":", 1)
        suit_order = {suit: index for index, suit in enumerate(order)}
        rank_sign = 1 if direction == "asc" else -1
        return sorted(
            hand,
            key=lambda tile: (suit_order[tile_suit(tile)], rank_sign * tile_rank(tile)),
        )
