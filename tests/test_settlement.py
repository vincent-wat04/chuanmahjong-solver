from collections import Counter

from chuanmahjong.rules import GameState
from chuanmahjong.settlement import ScoringRules, SettlementEngine
from chuanmahjong.tiles import parse_tile, parse_tiles


def test_self_draw_settlement_is_zero_sum_and_charges_active_players():
    hand = parse_tiles("123m456m789m123s55s")
    state = GameState.new(hand, dealer="self", player_count=3)
    engine = SettlementEngine(ScoringRules(self_draw_fan=1))
    result = engine.settle_win(state, "self", hand, source=None)
    assert result.points_per_payer == 2
    assert result.deltas["self"] == 4
    assert result.deltas["right"] == -2
    assert result.deltas["left"] == -2
    assert sum(result.deltas.values()) == 0


def test_discard_win_only_charges_source():
    state = GameState.new(parse_tiles("123456m258p34679s"), dealer="self", player_count=3)
    concealed = parse_tiles("123m456m789m123s5s")
    engine = SettlementEngine()
    result = engine.settle_win(
        state,
        "right",
        concealed,
        source="self",
        winning_tile=parse_tile("5s"),
    )
    assert result.deltas["right"] > 0
    assert result.deltas["self"] == -result.deltas["right"]
    assert result.deltas["left"] == 0


def test_gang_settlements_are_zero_sum():
    state = GameState.new(parse_tiles("123456m258p34679s"), dealer="self", player_count=3)
    engine = SettlementEngine()
    concealed = engine.settle_gang(state, "self", "an")
    exposed = engine.settle_gang(state, "right", "ming", source="self")
    added = engine.settle_gang(state, "left", "add")
    assert sum(concealed.values()) == 0
    assert sum(exposed.values()) == 0
    assert sum(added.values()) == 0
    assert concealed["self"] == 4
    assert exposed["self"] == -2


def test_flower_pig_penalty_is_zero_sum():
    state = GameState.new(parse_tiles("123456m258p34679s"), dealer="self", player_count=3)
    state.players["left"].dingque = "p"
    state.players["right"].won = True
    hands = {
        "self": state.own.hand.copy(),
        "right": parse_tiles("123m456m789m123s5s"),
        "left": parse_tiles("123m456m258p34s"),
    }
    result = SettlementEngine().settle_end(state, hands)
    assert result.flower_pigs == ("left",)
    assert result.deltas["left"] < 0
    assert sum(result.deltas.values()) == 0


def test_apply_deltas_accumulates_scores():
    scores = Counter({"self": 0, "right": 0})
    SettlementEngine.apply_deltas(scores, {"self": 2, "right": -2})
    SettlementEngine.apply_deltas(scores, {"self": -1, "right": 1})
    assert scores == Counter({"self": 1, "right": -1})
