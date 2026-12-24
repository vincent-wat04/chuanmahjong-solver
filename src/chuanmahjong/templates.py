"""Exact winning-hand templates and conditional hidden-hand proposals."""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from functools import lru_cache
from typing import Sequence

from .tiles import SUITS, tile_suit


@dataclass(frozen=True)
class WinningTemplateSummary:
    winning_tile: int
    open_melds: int
    templates: tuple[tuple[int, ...], ...]
    prior_probability: float


def _meld_patterns(dingque: str | None) -> tuple[tuple[int, ...], ...]:
    patterns: list[tuple[int, ...]] = []
    for tile in range(27):
        if dingque and tile_suit(tile) == dingque:
            continue
        triplet = [0] * 27
        triplet[tile] = 3
        patterns.append(tuple(triplet))
        if tile % 9 <= 6:
            sequence = [0] * 27
            sequence[tile] = sequence[tile + 1] = sequence[tile + 2] = 1
            patterns.append(tuple(sequence))
    return tuple(patterns)


@lru_cache(maxsize=256)
def winning_hand_templates(
    winning_tile: int,
    open_melds: int = 0,
    dingque: str | None = None,
) -> tuple[tuple[int, ...], ...]:
    """Enumerate concealed pre-win count vectors completed by ``winning_tile``."""
    if not 0 <= open_melds <= 4:
        raise ValueError("副露组数必须为 0..4")
    if dingque and tile_suit(winning_tile) == dingque:
        return ()
    groups_needed = 4 - open_melds
    patterns = _meld_patterns(dingque)
    completed: set[tuple[int, ...]] = set()

    for eye in range(27):
        if dingque and tile_suit(eye) == dingque:
            continue
        counts = [0] * 27
        counts[eye] = 2

        def visit(pattern_start: int, groups_left: int) -> None:
            if groups_left == 0:
                if counts[winning_tile] <= 0:
                    return
                before = counts.copy()
                before[winning_tile] -= 1
                completed.add(tuple(before))
                return
            for index in range(pattern_start, len(patterns)):
                pattern = patterns[index]
                if any(counts[tile] + pattern[tile] > 4 for tile in range(27)):
                    continue
                for tile in range(27):
                    counts[tile] += pattern[tile]
                visit(index, groups_left - 1)
                for tile in range(27):
                    counts[tile] -= pattern[tile]

        visit(0, groups_needed)

    # Sichuan seven pairs, including four-of-a-kind as two pairs.
    if open_melds == 0:
        pair_counts = [0] * 27

        def pairs(start: int, units_left: int) -> None:
            if units_left == 0:
                if pair_counts[winning_tile] <= 0:
                    return
                before = pair_counts.copy()
                before[winning_tile] -= 1
                completed.add(tuple(before))
                return
            for tile in range(start, 27):
                if dingque and tile_suit(tile) == dingque:
                    continue
                if pair_counts[tile] >= 4:
                    continue
                pair_counts[tile] += 2
                pairs(tile, units_left - 1)
                pair_counts[tile] -= 2

        pairs(0, 7)
    return tuple(completed)


def feasible_winning_templates(
    winning_tile: int,
    available_counts: Sequence[int],
    *,
    open_melds: int = 0,
    dingque: str | None = None,
    concealed_count: int | None = None,
) -> tuple[tuple[int, ...], ...]:
    expected = concealed_count if concealed_count is not None else 13 - 3 * open_melds
    return tuple(
        template
        for template in winning_hand_templates(winning_tile, open_melds, dingque)
        if sum(template) == expected
        and all(template[tile] <= available_counts[tile] for tile in range(27))
    )


def template_prior_probability(
    templates: Sequence[Sequence[int]],
    available_counts: Sequence[int],
    concealed_count: int,
) -> float:
    """Exact multivariate-hypergeometric prior mass of disjoint hand templates."""
    total_tiles = sum(available_counts)
    denominator = math.comb(total_tiles, concealed_count)
    if denominator == 0:
        return 0.0
    numerator = 0
    for template in templates:
        ways = 1
        for available, selected in zip(available_counts, template):
            ways *= math.comb(available, selected)
        numerator += ways
    return min(1.0, numerator / denominator)


def sample_conditional_template(
    templates: Sequence[tuple[int, ...]],
    available_counts: Sequence[int],
    rng: random.Random,
) -> tuple[int, ...]:
    if not templates:
        raise ValueError("没有可采样的胡牌模板")
    weights: list[int] = []
    for template in templates:
        ways = 1
        for available, selected in zip(available_counts, template):
            ways *= math.comb(available, selected)
        weights.append(ways)
    return rng.choices(list(templates), weights=weights, k=1)[0]
