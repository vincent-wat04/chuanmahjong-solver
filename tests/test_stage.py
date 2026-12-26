from chuanmahjong.rules import GameState
from chuanmahjong.stage import RoundStage, StagePriorModel, assess_stage
from chuanmahjong.tiles import parse_tiles


def test_stage_thresholds_scale_for_three_and_four_players():
    state = GameState.new(parse_tiles("123456m258p34679s"), dealer="self", player_count=3)
    assert assess_stage(state).stage == RoundStage.EARLY
    state.wall_remaining = 30
    assert assess_stage(state).stage == RoundStage.MIDDLE
    state.wall_remaining = 12
    assert assess_stage(state).stage == RoundStage.LATE
    state.wall_remaining = 5
    assert assess_stage(state).stage == RoundStage.ENDGAME


def test_late_stage_prior_favors_coherent_shapes_softly():
    model = StagePriorModel()
    coherent = parse_tiles("123m456m789p1123s")
    scattered = parse_tiles("147m258p147s2589m")
    coherent_likelihood = model.likelihood(coherent, 0, RoundStage.ENDGAME)
    scattered_likelihood = model.likelihood(scattered, 0, RoundStage.ENDGAME)
    assert coherent_likelihood > scattered_likelihood
    assert model.likelihood(coherent, 0, RoundStage.EARLY) == 1.0
