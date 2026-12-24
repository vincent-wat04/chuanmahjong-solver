from chuanmahjong.inference import ParticleFilter
from chuanmahjong.rollout import (
    AdaptiveRolloutAllocator,
    AdaptiveRolloutBudget,
    PosteriorRolloutEngine,
    RolloutConfig,
    RolloutOutcome,
)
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


def test_adaptive_allocator_stops_clear_winner_and_expands_close_actions():
    budget = AdaptiveRolloutBudget(initial_per_action=4, batch_size=2, max_per_action=12)
    allocator = AdaptiveRolloutAllocator(budget, seed=85)

    def clear_simulator(action: int, seed: int) -> RolloutOutcome:
        return RolloutOutcome(
            won=action == 1,
            win_turn=1 if action == 1 else None,
            net_score=10 if action == 1 else -10,
            opponent_actions=0,
            deal_ins=0,
        )

    clear = allocator.evaluate([1, 2], clear_simulator)
    assert clear[1].samples == 4
    assert clear[2].samples == 4

    def close_simulator(action: int, seed: int) -> RolloutOutcome:
        score = 1 if (seed + action) % 2 else 0
        return RolloutOutcome(False, None, score, 0, 0)

    close = allocator.evaluate([1, 2], close_simulator)
    assert close[1].samples > 4
    assert close[2].samples > 4
    assert close[1].samples <= 12


def test_strategy_adaptive_recommendation_allocates_samples():
    state = prepared_state()
    particle_filter = ParticleFilter(state, size=100, max_size=300, seed=86)
    recommendations = StrategyEngine(particle_filter, seed=87).recommend_discards_adaptive(
        state,
        budget=AdaptiveRolloutBudget(
            initial_per_action=2,
            batch_size=1,
            max_per_action=3,
        ),
        horizon=2,
        opponent_action_limit=1,
    )
    assert recommendations
    assert any("自适应模拟" in reason for reason in recommendations[0].reasons)


def test_hybrid_policy_keeps_or_safely_overrides_efficiency():
    state = prepared_state()
    particle_filter = ParticleFilter(state, size=100, max_size=300, seed=88)
    recommendations = StrategyEngine(particle_filter, seed=89).recommend_discards_hybrid(
        state,
        rollout_count=3,
        horizon=2,
        opponent_action_limit=1,
    )
    assert recommendations
    assert any(
        "牌效率基线" in reason or "安全改进门槛" in reason
        for reason in recommendations[0].reasons
    )
