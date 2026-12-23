import pytest

from chuanmahjong.simulation import (
    EfficiencyAgent,
    GameSimulator,
    RandomLegalAgent,
    TournamentRunner,
    binary_log_loss,
    brier_score,
    calibration_curve,
    evaluate_hidden_hand_posterior,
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
