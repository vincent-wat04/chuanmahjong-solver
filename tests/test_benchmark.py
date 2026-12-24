from chuanmahjong.simulation.benchmark import run_benchmark


def test_benchmark_produces_comparable_metrics():
    report = run_benchmark(
        games=1,
        particles=100,
        seed=950,
        metric_events=6,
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
