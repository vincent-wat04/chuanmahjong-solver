import pytest

from chuanmahjong.rules import GameState
from chuanmahjong.tiles import parse_tile, parse_tiles


def game():
    return GameState.new(parse_tiles("123456m258p34679s"), dealer="self")


def test_forced_dingque_discard():
    state = game()
    state.apply({"type": "dingque", "player": "self", "suit": "p"})
    with pytest.raises(ValueError, match="必须先打缺门"):
        state.apply({"type": "discard", "player": "self", "tile": parse_tile("1m")})
    state.apply({"type": "discard", "player": "self", "tile": parse_tile("8p")})
    assert state.own.concealed_count == 13


def test_public_discard_and_peng_conserve_tiles():
    state = game()
    seven_s = parse_tile("7s")
    state.apply({"type": "discard", "player": "self", "tile": seven_s})
    state.apply({"type": "peng", "player": "right", "tile": seven_s, "source": "self"})
    assert state.revealed_counts[seven_s] == 3
    assert state.players["right"].concealed_count == 11
    assert state.players["right"].melds[0].kind == "peng"


def test_records_pass_hu_without_changing_tiles():
    state = game()
    tile = parse_tile("7s")
    state.apply({"type": "discard", "player": "self", "tile": tile})
    before = state.visible_counts()
    state.apply({"type": "pass_hu", "player": "right"})
    assert state.visible_counts() == before
    assert "right" in state.passed_hu


def test_records_dingque_clear_timing():
    state = game()
    state.apply({"type": "dingque", "player": "right", "suit": "m"})
    state.apply({"type": "discard", "player": "right", "tile": parse_tile("1m")})
    assert state.players["right"].cleared_dingque_event is None
    state.apply({"type": "discard", "player": "right", "tile": parse_tile("5p")})
    assert state.players["right"].cleared_dingque_event is not None


def test_rejects_fifth_visible_copy():
    state = game()
    tile = parse_tile("1m")
    state.revealed_counts[tile] = 4
    with pytest.raises(ValueError, match="超过四张"):
        state.apply({"type": "discard", "player": "right", "tile": tile})
