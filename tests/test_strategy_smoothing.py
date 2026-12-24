import pytest

from chuanmahjong.simulation import EfficiencyAgent, GameSimulator, RouteMixtureAgent
from chuanmahjong.strategy_smoothing import smooth_strategy_trace


def test_offline_strategy_smoothing_and_viterbi():
    agents = {
        "self": EfficiencyAgent(seed=110),
        "right": RouteMixtureAgent(seed=111),
        "left": EfficiencyAgent(seed=112),
    }
    trace = GameSimulator(agents, player_count=3, seed=113).play().trace
    result = smooth_strategy_trace(trace, "right", particles=100, seed=114)
    assert result.event_indices
    assert len(result.filtered) == len(result.smoothed)
    assert len(result.viterbi_path) == len(result.filtered)
    for probabilities in result.filtered + result.smoothed:
        assert sum(probabilities.values()) == pytest.approx(1.0)
    assert result.filtered_cross_entropy >= 0
    assert result.smoothed_cross_entropy >= 0
