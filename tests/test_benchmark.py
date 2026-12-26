from chuanmahjong.simulation.benchmark import (
    paired_bootstrap_interval,
    run_benchmark,
    run_hybrid_benchmark,
    run_position_decision_benchmark,
)


def test_benchmark_produces_comparable_metrics():
    report = run_benchmark(
        games=1,
        particles=100,
        seed=950,
        metric_events=6,
        solver_rollouts=2,
    )
    assert report.games == 1
    assert report.hidden_tile_mse >= 0
    assert report.route_cross_entropy >= 0
    assert report.action_negative_log_likelihood >= 0
    assert report.posterior_uniform_action_nll > 0
    assert report.uniform_legal_action_nll > 0
    assert 0 <= report.efficiency_self_win_rate <= 1
    assert 0 <= report.bayesian_self_win_rate <= 1
    assert isinstance(report.bayesian_average_net_score, float)
    assert isinstance(report.efficiency_worst_quintile_score, float)
    assert report.paired_net_score_ci_low <= report.bayesian_minus_efficiency_net_score
    assert report.bayesian_minus_efficiency_net_score <= report.paired_net_score_ci_high


def test_paired_bootstrap_interval_tracks_constant_difference():
    low, high = paired_bootstrap_interval([2.0] * 20, samples=200, seed=951)
    assert low == 2.0
    assert high == 2.0


def test_hybrid_benchmark_compares_three_policies():
    report = run_hybrid_benchmark(
        games=1,
        particles=100,
        rollouts=2,
        seed=960,
    )
    assert report.games == 1
    assert 0 <= report.hybrid_win_rate <= 1
    assert isinstance(report.hybrid_average_score, float)
    assert report.hybrid_ci[0] <= report.hybrid_minus_efficiency <= report.hybrid_ci[1]
    assert 0 <= report.hybrid_override_rate <= 1


def test_position_decision_benchmark_is_paired():
    report = run_position_decision_benchmark(
        games=1,
        particles=100,
        rollouts=2,
        seed=970,
    )
    assert report.games == 1
    assert report.paired_score_ci[0] <= report.paired_score_difference <= report.paired_score_ci[1]
    assert report.strong_paired_score_ci[0] <= report.strong_paired_score_difference <= report.strong_paired_score_ci[1]
    assert 0 <= report.with_position_override_rate <= 1
    assert 0 <= report.strong_position_override_rate <= 1
