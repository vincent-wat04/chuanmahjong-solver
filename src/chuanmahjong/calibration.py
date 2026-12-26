"""Grid-search calibration for latent strategy transition and action parameters."""

from __future__ import annotations

import itertools
from dataclasses import dataclass
from typing import Iterable, Sequence

from .opponent_model import StrategyPosteriorModel
from .simulation.evaluation import evaluate_action_predictions
from .simulation.model import GameTrace
from .strategy_smoothing import smooth_strategy_trace


@dataclass(frozen=True)
class StrategyParameters:
    persistence: float
    mode_temperature: float
    action_temperature: float
    random_action: float

    def build(self) -> StrategyPosteriorModel:
        return StrategyPosteriorModel(
            persistence=self.persistence,
            mode_temperature=self.mode_temperature,
            action_temperature=self.action_temperature,
            random_action=self.random_action,
        )


@dataclass(frozen=True)
class CalibrationCandidate:
    parameters: StrategyParameters
    training_cross_entropy: float
    validation_cross_entropy: float


@dataclass(frozen=True)
class CalibrationResult:
    best: CalibrationCandidate
    candidates: tuple[CalibrationCandidate, ...]


def parameter_grid(
    *,
    persistence: Sequence[float] = (0.65, 0.82, 0.92),
    mode_temperature: Sequence[float] = (1.0, 1.5, 2.0),
    action_temperature: Sequence[float] = (0.7, 1.0, 1.4),
    random_action: Sequence[float] = (0.05, 0.10, 0.20),
) -> tuple[StrategyParameters, ...]:
    return tuple(
        StrategyParameters(*values)
        for values in itertools.product(
            persistence,
            mode_temperature,
            action_temperature,
            random_action,
        )
    )


def calibrate_strategy_model(
    training_traces: Sequence[GameTrace],
    validation_traces: Sequence[GameTrace],
    target_seat: str,
    *,
    candidates: Iterable[StrategyParameters] | None = None,
    particles: int = 100,
    max_actions: int | None = 20,
    seed: int = 0,
) -> CalibrationResult:
    if not training_traces or not validation_traces:
        raise ValueError("训练和验证轨迹都不能为空")
    parameter_candidates = tuple(candidates or parameter_grid())
    if not parameter_candidates:
        raise ValueError("参数候选不能为空")
    results: list[CalibrationCandidate] = []
    for candidate_index, parameters in enumerate(parameter_candidates):
        model = parameters.build()
        training = _mean_cross_entropy(
            training_traces,
            target_seat,
            model,
            particles,
            max_actions,
            seed + candidate_index * 10_000,
        )
        validation = _mean_cross_entropy(
            validation_traces,
            target_seat,
            model,
            particles,
            max_actions,
            seed + candidate_index * 10_000 + 5_000,
        )
        results.append(
            CalibrationCandidate(
                parameters=parameters,
                training_cross_entropy=training,
                validation_cross_entropy=validation,
            )
        )
    best = min(results, key=lambda result: result.validation_cross_entropy)
    return CalibrationResult(best=best, candidates=tuple(results))


def _mean_cross_entropy(
    traces: Sequence[GameTrace],
    target_seat: str,
    model: StrategyPosteriorModel,
    particles: int,
    max_actions: int | None,
    seed: int,
) -> float:
    scores = []
    for index, trace in enumerate(traces):
        result = smooth_strategy_trace(
            trace,
            target_seat,
            particles=particles,
            seed=seed + index,
            strategy_model=model,
            max_actions=max_actions,
        )
        scores.append(result.filtered_cross_entropy)
    return sum(scores) / len(scores)


def calibrate_action_model(
    training_traces: Sequence[GameTrace],
    validation_traces: Sequence[GameTrace],
    *,
    candidates: Iterable[StrategyParameters],
    particles: int = 100,
    max_events: int = 20,
    seed: int = 0,
) -> CalibrationResult:
    """Select parameters by held-out next-discard negative log likelihood."""
    parameter_candidates = tuple(candidates)
    if not training_traces or not validation_traces or not parameter_candidates:
        raise ValueError("训练、验证轨迹和参数候选都不能为空")
    results: list[CalibrationCandidate] = []
    for candidate_index, parameters in enumerate(parameter_candidates):
        model = parameters.build()

        def score(traces: Sequence[GameTrace], offset: int) -> float:
            values = []
            for trace_index, trace in enumerate(traces):
                metrics = evaluate_action_predictions(
                    trace,
                    particles=particles,
                    max_particles=particles * 3,
                    seed=seed + offset + candidate_index * 10_000 + trace_index,
                    max_events=max_events,
                    strategy_model=model,
                )
                values.append(metrics.negative_log_likelihood)
            return sum(values) / len(values)

        results.append(
            CalibrationCandidate(
                parameters=parameters,
                training_cross_entropy=score(training_traces, 0),
                validation_cross_entropy=score(validation_traces, 5_000),
            )
        )
    best = min(results, key=lambda result: result.validation_cross_entropy)
    return CalibrationResult(best=best, candidates=tuple(results))
