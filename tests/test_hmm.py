import itertools

import pytest

from chuanmahjong.hmm import enumerate_hmm_posterior, forward_backward


def test_forward_backward_matches_complete_path_enumeration():
    initial = [0.6, 0.4]
    transitions = [
        [[0.8, 0.2], [0.3, 0.7]],
        [[0.75, 0.25], [0.2, 0.8]],
    ]
    emissions = [
        [0.9, 0.2],
        [0.4, 0.8],
        [0.3, 0.9],
    ]
    result = forward_backward(initial, transitions, emissions)
    exact = enumerate_hmm_posterior(initial, transitions, emissions)
    for calculated, expected in zip(result.smoothed, exact):
        assert calculated == pytest.approx(expected)
    assert all(sum(row) == pytest.approx(1.0) for row in result.filtered)
    assert all(sum(row) == pytest.approx(1.0) for row in result.smoothed)


def test_future_observation_changes_smoothed_past_but_not_forward_value():
    initial = [0.5, 0.5]
    transitions = [[[0.95, 0.05], [0.05, 0.95]]]
    emissions = [[0.5, 0.5], [0.05, 0.95]]
    result = forward_backward(initial, transitions, emissions)
    assert result.filtered[0] == pytest.approx((0.5, 0.5))
    assert result.smoothed[0][1] > 0.5


def test_viterbi_path_is_global_maximum():
    initial = [0.55, 0.45]
    transitions = [
        [[0.85, 0.15], [0.25, 0.75]],
        [[0.85, 0.15], [0.25, 0.75]],
    ]
    emissions = [[0.8, 0.3], [0.2, 0.9], [0.3, 0.85]]
    result = forward_backward(initial, transitions, emissions)

    def probability(path):
        value = initial[path[0]] * emissions[0][path[0]]
        for time in range(1, len(path)):
            value *= transitions[time - 1][path[time - 1]][path[time]]
            value *= emissions[time][path[time]]
        return value

    paths = list(itertools.product(range(2), repeat=3))
    expected = max(paths, key=probability)
    assert result.viterbi_path == expected
