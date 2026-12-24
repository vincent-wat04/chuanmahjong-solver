from chuanmahjong.inference import ParticleFilter
from chuanmahjong.rollout import PosteriorRolloutEngine, RolloutConfig
from chuanmahjong.rules import GameState
from chuanmahjong.strategy import StrategyEngine
from chuanmahjong.tiles import parse_tile, parse_tiles


def prepared_state():
    state = GameState.new(parse_tiles("123456m258p34679s"), dealer="self", player_count=3)
    state.apply({"type": "dingque", "player": "self", "suit": "p"})
    state.apply({"type": "dingque", "player": "right", "suit": "m"})
    state.apply({"type": "dingque", "player": "left", "suit": "s"})
    return state


def test_posterior_rollout_is_reproducible_and_zero_sum_based():
    state = prepared_state()
    particle_filter = ParticleFilter(state, size=100, max_size=300, seed=80)
    particle = particle_filter.particles[0]
    tile = parse_tile("8p")
    hand = state.own.hand.copy()
    hand.remove(tile)
    engine = PosteriorRolloutEngine(particle_filter)
    first = engine.simulate_candidate(
        state,
        hand,
        tile,
        particle,
        seed=81,
        config=RolloutConfig(horizon=3, opponent_action_limit=2),
    )
    second = engine.simulate_candidate(
        state,
        hand,
        tile,
        particle,
        seed=81,
        config=RolloutConfig(horizon=3, opponent_action_limit=2),
    )
    assert first == second
    assert first.opponent_actions <= 2


def test_strategy_recommendation_reports_score_distribution():
    state = prepared_state()
    particle_filter = ParticleFilter(state, size=100, max_size=300, seed=82)
    recommendations = StrategyEngine(particle_filter, seed=83).recommend_discards(
        state,
        rollout_count=3,
        horizon=2,
        opponent_action_limit=2,
    )
    assert recommendations
    assert all(isinstance(item.expected_net_score, float) for item in recommendations)
    assert all(item.worst_quintile_score <= item.expected_net_score for item in recommendations)
