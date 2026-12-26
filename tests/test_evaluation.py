import pytest

from chuanmahjong.simulation import (
    EfficiencyAgent,
    GameSimulator,
    RandomLegalAgent,
    RouteMixtureAgent,
    TournamentRunner,
    binary_log_loss,
    brier_score,
    calibration_curve,
    evaluate_action_predictions,
    evaluate_hidden_hand_posterior,
    evaluate_position_ablation,
    evaluate_route_posterior,
    evaluate_stage_ablation,
)


def test_probability_metrics_have_expected_values():
    probabilities = [0.0, 0.25, 0.75, 1.0]
    outcomes = [False, False, True, True]
    assert brier_score(probabilities, outcomes) == pytest.approx(0.03125)
    assert binary_log_loss(probabilities, outcomes) >= 0
    curve = calibration_curve(probabilities, outcomes, bins=2)
    assert sum(item.count for item in curve) == 4


def test_tournament_runner_is_reproducible():
    def factory(seat: str, seed: int):
        return RandomLegalAgent(seed=seed)

    first, _ = TournamentRunner(factory, player_count=3, base_seed=50).run(4)
    second, _ = TournamentRunner(factory, player_count=3, base_seed=50).run(4)
    assert first.winner_counts == second.winner_counts
    assert first.first_winner_counts == second.first_winner_counts
    assert first.average_events == second.average_events


def test_hidden_hand_posterior_replay_scores_ground_truth():
    agents = {
        "self": EfficiencyAgent(seed=1),
        "right": RandomLegalAgent(seed=2),
        "left": RandomLegalAgent(seed=3),
    }
    trace = GameSimulator(agents, player_count=3, seed=51).play().trace
    metrics = evaluate_hidden_hand_posterior(
        trace,
        particles=100,
        max_particles=300,
        seed=4,
    )
    assert metrics.observations > 0
    assert metrics.tile_count_mse >= 0
    assert metrics.exact_count_log_loss >= 0


def test_route_posterior_metrics_replay_labelled_agent():
    agents = {
        "self": EfficiencyAgent(seed=10),
        "right": RouteMixtureAgent(seed=11),
        "left": RandomLegalAgent(seed=12),
    }
    trace = GameSimulator(agents, player_count=3, seed=52).play().trace
    metrics = evaluate_route_posterior(
        trace,
        "right",
        particles=100,
        max_particles=300,
        seed=13,
        max_events=20,
    )
    assert metrics.observations > 0
    assert metrics.cross_entropy >= 0
    assert metrics.multiclass_brier >= 0
    assert 0 <= metrics.top_one_accuracy <= 1


def test_action_prediction_metrics_score_observed_discards():
    agents = {
        "self": EfficiencyAgent(seed=20),
        "right": RouteMixtureAgent(seed=21),
        "left": RandomLegalAgent(seed=22),
    }
    trace = GameSimulator(agents, player_count=3, seed=53).play().trace
    metrics = evaluate_action_predictions(
        trace,
        particles=100,
        max_particles=300,
        seed=23,
        max_events=15,
    )
    assert metrics.observations > 0
    assert metrics.negative_log_likelihood >= 0
    assert metrics.posterior_uniform_negative_log_likelihood >= 0
    assert metrics.uniform_legal_negative_log_likelihood >= 0
    assert 0 <= metrics.top_one_accuracy <= 1
    assert 0 <= metrics.top_three_accuracy <= 1


def test_position_ablation_runs_on_identical_trace():
    agents = {
        "self": EfficiencyAgent(seed=24),
        "right": RouteMixtureAgent(seed=25),
        "left": RandomLegalAgent(seed=26),
    }
    trace = GameSimulator(agents, player_count=3, seed=54).play().trace
    report = evaluate_position_ablation(
        [trace],
        particles=100,
        max_events=6,
        seed=27,
    )
    assert report.games == 1
    assert report.hidden_mse_with_position >= 0
    assert report.hidden_mse_without_position >= 0
    assert report.action_nll_with_position >= 0
    assert report.action_nll_without_position >= 0
    assert report.hidden_mse_strong_position >= 0
    assert report.action_nll_strong_position >= 0


def test_stage_ablation_runs_on_identical_trace():
    agents = {
        "self": EfficiencyAgent(seed=28),
        "right": RouteMixtureAgent(seed=29),
        "left": RandomLegalAgent(seed=30),
    }
    trace = GameSimulator(agents, player_count=3, seed=55).play().trace
    report = evaluate_stage_ablation(
        [trace],
        particles=100,
        max_events=20,
        seed=31,
    )
    assert report.games == 1
    assert report.hidden_mse_with_stage >= 0
    assert report.hidden_mse_without_stage >= 0
