"""Small exact HMM forward, backward, smoothing, and Viterbi utilities."""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass
from typing import Sequence


@dataclass(frozen=True)
class HMMResult:
    filtered: tuple[tuple[float, ...], ...]
    backward: tuple[tuple[float, ...], ...]
    smoothed: tuple[tuple[float, ...], ...]
    viterbi_path: tuple[int, ...]
    log_likelihood: float


def forward_backward(
    initial: Sequence[float],
    transitions: Sequence[Sequence[Sequence[float]]],
    emissions: Sequence[Sequence[float]],
) -> HMMResult:
    states = len(initial)
    times = len(emissions)
    if times == 0 or len(transitions) != times - 1:
        raise ValueError("emissions 不能为空，transitions 数量必须为 T-1")
    _validate_distribution(initial, states)
    for emission in emissions:
        if len(emission) != states or any(value < 0 for value in emission):
            raise ValueError("emission 维度或概率非法")
    for matrix in transitions:
        if len(matrix) != states:
            raise ValueError("转移矩阵维度非法")
        for row in matrix:
            _validate_distribution(row, states)

    filtered: list[tuple[float, ...]] = []
    scales: list[float] = []
    first = [initial[state] * emissions[0][state] for state in range(states)]
    first, scale = _normalize_with_scale(first)
    filtered.append(tuple(first))
    scales.append(scale)

    for time in range(1, times):
        matrix = transitions[time - 1]
        predicted = [
            sum(filtered[time - 1][previous] * matrix[previous][current] for previous in range(states))
            for current in range(states)
        ]
        values = [predicted[state] * emissions[time][state] for state in range(states)]
        values, scale = _normalize_with_scale(values)
        filtered.append(tuple(values))
        scales.append(scale)

    backward: list[tuple[float, ...]] = [tuple()] * times
    backward[-1] = tuple(1.0 for _ in range(states))
    for time in range(times - 2, -1, -1):
        matrix = transitions[time]
        values = [
            sum(
                matrix[current][following]
                * emissions[time + 1][following]
                * backward[time + 1][following]
                for following in range(states)
            )
            for current in range(states)
        ]
        values, _ = _normalize_with_scale(values)
        backward[time] = tuple(values)

    smoothed: list[tuple[float, ...]] = []
    for time in range(times):
        values = [
            filtered[time][state] * backward[time][state]
            for state in range(states)
        ]
        values, _ = _normalize_with_scale(values)
        smoothed.append(tuple(values))

    path = viterbi(initial, transitions, emissions)
    return HMMResult(
        filtered=tuple(filtered),
        backward=tuple(backward),
        smoothed=tuple(smoothed),
        viterbi_path=path,
        log_likelihood=sum(math.log(scale) for scale in scales),
    )


def viterbi(
    initial: Sequence[float],
    transitions: Sequence[Sequence[Sequence[float]]],
    emissions: Sequence[Sequence[float]],
) -> tuple[int, ...]:
    states = len(initial)
    scores = [
        _safe_log(initial[state]) + _safe_log(emissions[0][state])
        for state in range(states)
    ]
    parents: list[list[int]] = []
    for time in range(1, len(emissions)):
        matrix = transitions[time - 1]
        next_scores: list[float] = []
        next_parents: list[int] = []
        for current in range(states):
            options = [
                scores[previous] + _safe_log(matrix[previous][current])
                for previous in range(states)
            ]
            parent = max(range(states), key=options.__getitem__)
            next_scores.append(options[parent] + _safe_log(emissions[time][current]))
            next_parents.append(parent)
        scores = next_scores
        parents.append(next_parents)
    final = max(range(states), key=scores.__getitem__)
    path = [final]
    for time in range(len(parents) - 1, -1, -1):
        path.append(parents[time][path[-1]])
    return tuple(reversed(path))


def enumerate_hmm_posterior(
    initial: Sequence[float],
    transitions: Sequence[Sequence[Sequence[float]]],
    emissions: Sequence[Sequence[float]],
) -> tuple[tuple[float, ...], ...]:
    """Brute-force reference implementation for tiny-HMM tests."""
    states = len(initial)
    times = len(emissions)
    paths: list[tuple[tuple[int, ...], float]] = []
    for path in itertools.product(range(states), repeat=times):
        probability = initial[path[0]] * emissions[0][path[0]]
        for time in range(1, times):
            probability *= transitions[time - 1][path[time - 1]][path[time]]
            probability *= emissions[time][path[time]]
        paths.append((path, probability))
    total = sum(probability for _, probability in paths)
    return tuple(
        tuple(
            sum(probability for path, probability in paths if path[time] == state) / total
            for state in range(states)
        )
        for time in range(times)
    )


def _validate_distribution(values: Sequence[float], states: int) -> None:
    if len(values) != states or any(value < 0 for value in values):
        raise ValueError("概率分布维度或数值非法")
    if not math.isclose(sum(values), 1.0, rel_tol=1e-9, abs_tol=1e-9):
        raise ValueError("概率分布之和必须为 1")


def _normalize_with_scale(values: Sequence[float]) -> tuple[list[float], float]:
    scale = sum(values)
    if scale <= 0:
        raise ValueError("观察序列概率为零")
    return [value / scale for value in values], scale


def _safe_log(value: float) -> float:
    return math.log(value) if value > 0 else float("-inf")
