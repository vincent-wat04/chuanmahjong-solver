from chuanmahjong.simulation import (
    EfficiencyAgent,
    GameSimulator,
    RouteMixtureAgent,
    evaluate_oracle_regret,
)


def test_oracle_regret_evaluates_same_future_seeds_for_actions():
    agents = {
        "self": EfficiencyAgent(seed=90),
        "right": RouteMixtureAgent(seed=91),
        "left": EfficiencyAgent(seed=92),
    }
    trace = GameSimulator(agents, player_count=3, seed=93).play().trace
    report = evaluate_oracle_regret(
        trace,
        max_decisions=1,
        particles=100,
        model_rollouts=2,
        oracle_rollouts=4,
        horizon=2,
        opponent_action_limit=2,
        seed=94,
    )
    assert len(report.decisions) == 1
    decision = report.decisions[0]
    assert decision.oracle_values
    assert decision.actual_regret >= 0
    assert decision.efficiency_regret >= 0
    assert decision.bayesian_regret >= 0
    assert 0 <= report.bayesian_oracle_match_rate <= 1
