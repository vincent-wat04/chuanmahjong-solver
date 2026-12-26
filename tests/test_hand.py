import random

from chuanmahjong.hand import (
    _standard_shanten,
    _standard_shanten_reference,
    effective_tiles,
    is_win,
    shanten,
)
from chuanmahjong.tiles import format_tiles, parse_tile, parse_tiles, to_counts


def test_tile_round_trip_and_compact_format():
    tiles = parse_tiles("123m456p789s")
    assert format_tiles(tiles) == "123m456p789s"
    assert parse_tile("5p") == 13


def test_standard_win_and_tenpai():
    winning = parse_tiles("123m123p123s789s11m")
    assert shanten(winning) == -1
    assert is_win(winning)

    tenpai = parse_tiles("123m123p123s789s1m")
    assert shanten(tenpai) == 0
    useful = effective_tiles(tenpai)
    assert parse_tile("1m") in useful
    assert parse_tile("4m") in useful


def test_sichuan_seven_pairs_quad_counts_as_two_pairs():
    hand = parse_tiles("1111m2233445566p")
    assert len(hand) == 14
    assert shanten(hand) == -1
    assert is_win(hand)


def test_dingque_blocks_win():
    hand = parse_tiles("123m123p123s789s11m")
    assert not is_win(hand, dingque="p")


def test_cached_suit_distance_matches_reference_search():
    random_source = random.Random(42)
    for _ in range(500):
        tile_total = random_source.choice([2, 5, 8, 11, 13, 14])
        counts = [0] * 27
        while sum(counts) < tile_total:
            tile = random_source.randrange(27)
            if counts[tile] < 4:
                counts[tile] += 1
        open_melds = max(0, (14 - tile_total) // 3) if tile_total in {2, 5, 8, 11, 14} else 0
        assert _standard_shanten(tuple(counts), open_melds) == _standard_shanten_reference(
            tuple(counts), open_melds
        )


def test_open_hand_win():
    # One open 777s meld plus three concealed melds and a pair.
    concealed = parse_tiles("123m456m789p11s")
    assert len(concealed) == 11
    assert is_win(concealed, open_melds=1)


def test_reported_open_gang_hand_is_a_win():
    concealed = parse_tiles("789m45566788s")
    assert len(concealed) == 11
    assert shanten(concealed, open_melds=1) == -1
    assert is_win(concealed, open_melds=1, dingque="p")
