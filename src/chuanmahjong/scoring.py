"""Winning pattern recognition for the supported Sichuan rule profile.

This module identifies patterns without fixing local-table fan values. Different
Sichuan tables assign different caps and multipliers, so payout configuration is
kept separate from hand truth.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Sequence

from .hand import is_win
from .tiles import tile_suit, to_counts


@dataclass(frozen=True)
class PatternResult:
    patterns: tuple[str, ...]
    roots: int = 0  # four-of-a-kind units in a seven-pairs hand


def recognize_patterns(
    concealed_tiles: Sequence[int],
    meld_tiles: Iterable[int] = (),
    *,
    open_melds: int = 0,
    dingque: str | None = None,
) -> PatternResult:
    """Recognize base, seven-pairs, pure-suit, all-pongs, and golden-hook hands."""
    meld_tiles = tuple(meld_tiles)
    if not is_win(concealed_tiles, open_melds, dingque):
        raise ValueError("手牌不是合法胡牌")

    counts = to_counts(concealed_tiles)
    patterns: list[str] = []
    pair_units = sum(count // 2 for count in counts)
    is_seven_pairs = open_melds == 0 and pair_units == 7
    roots = sum(count // 4 for count in counts) if is_seven_pairs else 0

    if is_seven_pairs:
        patterns.append("龙七对" if roots else "七对")
    elif _can_be_all_pongs(counts, 4 - open_melds):
        patterns.append("碰碰胡")
    else:
        patterns.append("基本胡")

    all_tiles = list(concealed_tiles) + list(meld_tiles)
    if all_tiles and len({tile_suit(tile) for tile in all_tiles}) == 1:
        patterns.append("清一色")

    if open_melds == 4 and len(concealed_tiles) == 2 and concealed_tiles[0] == concealed_tiles[1]:
        patterns.append("金钩钓")

    return PatternResult(patterns=tuple(patterns), roots=roots)


def _can_be_all_pongs(counts: Sequence[int], concealed_melds_needed: int) -> bool:
    for eye, count in enumerate(counts):
        if count < 2:
            continue
        reduced = list(counts)
        reduced[eye] -= 2
        triplets = 0
        valid = True
        for amount in reduced:
            if amount % 3:
                valid = False
                break
            triplets += amount // 3
        if valid and triplets == concealed_melds_needed:
            return True
    return False
