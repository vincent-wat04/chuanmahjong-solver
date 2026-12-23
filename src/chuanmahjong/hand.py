"""Exact shanten, winning-hand, and effective-tile calculations."""

from __future__ import annotations

from functools import lru_cache
from typing import Sequence

from .tiles import SUITS, tile_suit, to_counts


@lru_cache(maxsize=50_000)
def _standard_shanten_reference(counts: tuple[int, ...], open_melds: int) -> int:
    if not 0 <= open_melds <= 4:
        raise ValueError("副露组数必须为 0..4")

    work = list(counts)
    best = 8

    def visit(start: int, melds: int, taatsu: int, pair: int) -> None:
        nonlocal best
        total_melds = open_melds + melds
        if total_melds > 4:
            return

        index = start
        while index < 27 and work[index] == 0:
            index += 1
        if index == 27:
            usable_taatsu = min(taatsu, 4 - total_melds)
            value = 8 - 2 * total_melds - usable_taatsu - pair
            best = min(best, value)
            return

        count = work[index]
        rank = index % 9

        # Complete melds.
        if count >= 3:
            work[index] -= 3
            visit(index, melds + 1, taatsu, pair)
            work[index] += 3
        if rank <= 6 and work[index + 1] and work[index + 2]:
            work[index] -= 1
            work[index + 1] -= 1
            work[index + 2] -= 1
            visit(index, melds + 1, taatsu, pair)
            work[index] += 1
            work[index + 1] += 1
            work[index + 2] += 1

        # A pair may be the eyes or an incomplete meld.
        if count >= 2:
            if pair == 0:
                work[index] -= 2
                visit(index, melds, taatsu, 1)
                work[index] += 2
            work[index] -= 2
            visit(index, melds, taatsu + 1, pair)
            work[index] += 2

        # Ryanmen/penchan and kanchan incomplete sequences.
        if rank <= 7 and work[index + 1]:
            work[index] -= 1
            work[index + 1] -= 1
            visit(index, melds, taatsu + 1, pair)
            work[index] += 1
            work[index + 1] += 1
        if rank <= 6 and work[index + 2]:
            work[index] -= 1
            work[index + 2] -= 1
            visit(index, melds, taatsu + 1, pair)
            work[index] += 1
            work[index + 2] += 1

        # Treat one copy as isolated. Repeated visits consume all leftovers.
        work[index] -= 1
        visit(index, melds, taatsu, pair)
        work[index] += 1

    visit(0, 0, 0, 0)
    return best


@lru_cache(maxsize=150_000)
def _suit_decomposition_states(counts: tuple[int, ...]) -> tuple[tuple[int, int, int], ...]:
    """Return possible (melds, incomplete groups, eye) decompositions for one suit."""
    work = list(counts)
    states: set[tuple[int, int, int]] = set()

    def visit(start: int, melds: int, incomplete: int, eye: int) -> None:
        index = start
        while index < 9 and work[index] == 0:
            index += 1
        if index == 9:
            states.add((melds, incomplete, eye))
            return

        count = work[index]
        if count >= 3:
            work[index] -= 3
            visit(index, melds + 1, incomplete, eye)
            work[index] += 3
        if index <= 6 and work[index + 1] and work[index + 2]:
            work[index] -= 1
            work[index + 1] -= 1
            work[index + 2] -= 1
            visit(index, melds + 1, incomplete, eye)
            work[index] += 1
            work[index + 1] += 1
            work[index + 2] += 1

        if count >= 2:
            if eye == 0:
                work[index] -= 2
                visit(index, melds, incomplete, 1)
                work[index] += 2
            work[index] -= 2
            visit(index, melds, incomplete + 1, eye)
            work[index] += 2

        if index <= 7 and work[index + 1]:
            work[index] -= 1
            work[index + 1] -= 1
            visit(index, melds, incomplete + 1, eye)
            work[index] += 1
            work[index + 1] += 1
        if index <= 6 and work[index + 2]:
            work[index] -= 1
            work[index + 2] -= 1
            visit(index, melds, incomplete + 1, eye)
            work[index] += 1
            work[index + 2] += 1

        work[index] -= 1
        visit(index, melds, incomplete, eye)
        work[index] += 1

    visit(0, 0, 0, 0)
    return tuple(states)


@lru_cache(maxsize=500_000)
def _standard_shanten(counts: tuple[int, ...], open_melds: int) -> int:
    """Calculate standard distance by combining cached per-suit decompositions."""
    if not 0 <= open_melds <= 4:
        raise ValueError("副露组数必须为 0..4")
    suit_states = (
        _suit_decomposition_states(counts[0:9]),
        _suit_decomposition_states(counts[9:18]),
        _suit_decomposition_states(counts[18:27]),
    )
    best = 8
    for first in suit_states[0]:
        for second in suit_states[1]:
            for third in suit_states[2]:
                eye = first[2] + second[2] + third[2]
                if eye > 1:
                    continue
                melds = open_melds + first[0] + second[0] + third[0]
                if melds > 4:
                    continue
                incomplete = first[1] + second[1] + third[1]
                usable_incomplete = min(incomplete, 4 - melds)
                value = 8 - 2 * melds - usable_incomplete - eye
                best = min(best, value)
    return best


def seven_pairs_shanten(counts: Sequence[int], open_melds: int = 0) -> int:
    """Sichuan seven-pairs shanten; a four-of-a-kind counts as two pairs."""
    if open_melds:
        return 99
    pair_units = sum(count // 2 for count in counts)
    return 6 - pair_units


def steps_to_ready(
    tiles_or_counts: Sequence[int],
    open_melds: int = 0,
    *,
    counts_input: bool = False,
    allow_seven_pairs: bool = True,
) -> int:
    """Return minimum improvements needed before the hand is ready.

    -1 means already complete, 0 means one tile can complete the hand, and
    positive values count how many draw/discard improvements are still needed
    to reach that ready state. This value is traditionally called shanten.
    """
    counts = tuple(tiles_or_counts) if counts_input else to_counts(tiles_or_counts)
    if len(counts) != 27:
        raise ValueError("计数数组必须有 27 项")
    standard = _standard_shanten(counts, open_melds)
    if allow_seven_pairs:
        return min(standard, seven_pairs_shanten(counts, open_melds))
    return standard


def shanten(
    tiles_or_counts: Sequence[int],
    open_melds: int = 0,
    *,
    counts_input: bool = False,
    allow_seven_pairs: bool = True,
) -> int:
    """Backward-compatible name for :func:`steps_to_ready`."""
    return steps_to_ready(
        tiles_or_counts,
        open_melds,
        counts_input=counts_input,
        allow_seven_pairs=allow_seven_pairs,
    )


@lru_cache(maxsize=300_000)
def _can_form_exact_melds(counts: tuple[int, ...], groups_needed: int) -> bool:
    """Return whether all remaining tiles form exactly the requested melds."""
    if groups_needed == 0:
        return not any(counts)
    try:
        tile = next(index for index, count in enumerate(counts) if count)
    except StopIteration:
        return False

    work = list(counts)
    if work[tile] >= 3:
        work[tile] -= 3
        if _can_form_exact_melds(tuple(work), groups_needed - 1):
            return True
        work[tile] += 3

    rank = tile % 9
    if rank <= 6 and work[tile + 1] and work[tile + 2]:
        work[tile] -= 1
        work[tile + 1] -= 1
        work[tile + 2] -= 1
        if _can_form_exact_melds(tuple(work), groups_needed - 1):
            return True
    return False


def _is_standard_complete(counts: tuple[int, ...], open_melds: int) -> bool:
    groups_needed = 4 - open_melds
    for eye, count in enumerate(counts):
        if count < 2:
            continue
        reduced = list(counts)
        reduced[eye] -= 2
        if _can_form_exact_melds(tuple(reduced), groups_needed):
            return True
    return False


def is_win(
    tiles_or_counts: Sequence[int],
    open_melds: int = 0,
    dingque: str | None = None,
    *,
    counts_input: bool = False,
    allow_seven_pairs: bool = True,
) -> bool:
    counts = tuple(tiles_or_counts) if counts_input else to_counts(tiles_or_counts)
    if dingque and any(counts[index] for index in range(SUITS.index(dingque) * 9, SUITS.index(dingque) * 9 + 9)):
        return False
    required_concealed = 14 - open_melds * 3
    if sum(counts) != required_concealed:
        return False
    if allow_seven_pairs and open_melds == 0:
        pair_units = sum(count // 2 for count in counts)
        if pair_units == 7 and all(count % 2 == 0 for count in counts):
            return True
    return _is_standard_complete(counts, open_melds)


def effective_tiles(
    tiles_or_counts: Sequence[int],
    open_melds: int = 0,
    availability: Sequence[float] | None = None,
    *,
    counts_input: bool = False,
    dingque: str | None = None,
) -> dict[int, float]:
    """Return tiles that strictly lower shanten and their available counts."""
    counts = list(tiles_or_counts) if counts_input else list(to_counts(tiles_or_counts))
    current = steps_to_ready(counts, open_melds, counts_input=True)
    result: dict[int, float] = {}
    for tile in range(27):
        if counts[tile] >= 4:
            continue
        # Drawing the missing suit cannot produce a legal win and must be shed.
        if dingque and tile_suit(tile) == dingque:
            continue
        counts[tile] += 1
        improved = steps_to_ready(counts, open_melds, counts_input=True) < current
        counts[tile] -= 1
        if improved:
            left = availability[tile] if availability is not None else 4 - counts[tile]
            if left > 0:
                result[tile] = left
    return result


def hand_labels(tiles: Sequence[int], open_meld_tiles: Sequence[int] = ()) -> list[str]:
    """Return currently visible structural labels, not final scoring."""
    all_tiles = list(tiles) + list(open_meld_tiles)
    labels: list[str] = []
    suits = {tile_suit(tile) for tile in all_tiles}
    if len(suits) == 1:
        labels.append("清一色方向")
    counts = to_counts(tiles)
    if not open_meld_tiles and sum(count // 2 for count in counts) >= 5:
        labels.append("七对方向")
    if open_meld_tiles:
        labels.append("副露手")
    return labels
