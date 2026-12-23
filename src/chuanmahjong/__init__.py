"""Sichuan Mahjong solver."""

from .hand import effective_tiles, is_win, shanten, steps_to_ready
from .scoring import recognize_patterns
from .tiles import format_tile, format_tiles, parse_tile, parse_tiles

__all__ = [
    "effective_tiles",
    "format_tile",
    "format_tiles",
    "is_win",
    "parse_tile",
    "parse_tiles",
    "recognize_patterns",
    "shanten",
    "steps_to_ready",
]
