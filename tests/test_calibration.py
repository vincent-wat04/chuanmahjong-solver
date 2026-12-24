from chuanmahjong.calibration import (
    StrategyParameters,
    calibrate_action_model,
    calibrate_strategy_model,
)
from chuanmahjong.simulation import EfficiencyAgent, GameSimulator, RouteMixtureAgent


def make_trace(seed: int):
    agents = {
        "self": EfficiencyAgent(seed=seed + 1),
        "right": RouteMixtureAgent(seed=seed + 2),
        "left": EfficiencyAgent(seed=seed + 3),
    }
    return GameSimulator(agents, player_count=3, seed=seed).play().trace


def test_strategy_parameter_calibration_uses_separate_validation_traces():
    candidates = (
        StrategyParameters(0.65, 1.0, 0.8, 0.05),
        StrategyParameters(0.90, 2.0, 1.4, 0.20),
    )
    result = calibrate_strategy_model(
        [make_trace(130)],
        [make_trace(140)],
        "right",
        candidates=candidates,
        particles=100,
        max_actions=3,
        seed=150,
    )
    assert len(result.candidates) == 2
    assert result.best in result.candidates
    assert result.best.validation_cross_entropy >= 0


def test_action_model_calibration_uses_held_out_nll():
    candidates = (
        StrategyParameters(0.82, 1.5, 1.0, 0.10),
        StrategyParameters(0.82, 1.5, 1.0, 0.80),
    )
    result = calibrate_action_model(
        [make_trace(160)],
        [make_trace(170)],
        candidates=candidates,
        particles=100,
        max_events=5,
        seed=180,
    )
    assert len(result.candidates) == 2
    assert result.best.validation_cross_entropy == min(
        candidate.validation_cross_entropy for candidate in result.candidates
    )
