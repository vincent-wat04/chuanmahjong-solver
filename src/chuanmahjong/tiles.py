"""Tile encoding and parsing for the 27 Sichuan Mahjong tiles."""

from __future__ import annotations

import re
from collections.abc import Iterable, Sequence

SUITS = "mps"  # characters/wan, dots/tong, bamboo/tiao
SUIT_NAMES = {"m": "万", "p": "筒", "s": "条"}
_TILE_RE = re.compile(r"([1-9])([mps])$")
_GROUP_RE = re.compile(r"([1-9]+)([mps])")


def tile_id(suit: str, rank: int) -> int:
    if suit not in SUITS or not 1 <= rank <= 9:
        raise ValueError(f"非法牌：{rank}{suit}")
    return SUITS.index(suit) * 9 + rank - 1


def tile_suit(tile: int) -> str:
    _validate_tile_id(tile)
    return SUITS[tile // 9]


def tile_rank(tile: int) -> int:
    _validate_tile_id(tile)
    return tile % 9 + 1


def parse_tile(value: str) -> int:
    value = value.strip().lower()
    match = _TILE_RE.fullmatch(value)
    if not match:
        raise ValueError(f"无法识别牌 {value!r}，请使用 1m..9m、1p..9p、1s..9s")
    rank, suit = match.groups()
    return tile_id(suit, int(rank))


def parse_tiles(values: str | Iterable[str]) -> list[int]:
    """Parse either ``123m456p`` or an iterable such as ``[1m, 2m]``."""
    if isinstance(values, str):
        compact = values.replace(" ", "").replace(",", "").lower()
        if not compact:
            return []
        matches = list(_GROUP_RE.finditer(compact))
        if not matches or "".join(match.group(0) for match in matches) != compact:
            # A single ordinary tile gets a more focused error message.
            return [parse_tile(values)]
        result: list[int] = []
        for match in matches:
            ranks, suit = match.groups()
            result.extend(tile_id(suit, int(rank)) for rank in ranks)
        validate_counts(result)
        return result

    result = [parse_tile(value) for value in values]
    validate_counts(result)
    return result


def format_tile(tile: int) -> str:
    return f"{tile_rank(tile)}{tile_suit(tile)}"


def format_tiles(tiles: Sequence[int], compact: bool = True) -> str:
    ordered = sorted(tiles)
    if not compact:
        return " ".join(format_tile(tile) for tile in ordered)
    groups: list[str] = []
    for suit_index, suit in enumerate(SUITS):
        ranks = "".join(str(tile % 9 + 1) for tile in ordered if tile // 9 == suit_index)
        if ranks:
            groups.append(f"{ranks}{suit}")
    return "".join(groups)


def to_counts(tiles: Iterable[int]) -> tuple[int, ...]:
    counts = [0] * 27
    for tile in tiles:
        _validate_tile_id(tile)
        counts[tile] += 1
        if counts[tile] > 4:
            raise ValueError(f"{format_tile(tile)} 超过四张")
    return tuple(counts)


def from_counts(counts: Sequence[int]) -> list[int]:
    if len(counts) != 27:
        raise ValueError("计数数组必须有 27 项")
    return [tile for tile, count in enumerate(counts) for _ in range(count)]


def validate_counts(tiles: Iterable[int]) -> None:
    to_counts(tiles)


def _validate_tile_id(tile: int) -> None:
    if not isinstance(tile, int) or not 0 <= tile < 27:
        raise ValueError(f"非法牌编号：{tile!r}")
