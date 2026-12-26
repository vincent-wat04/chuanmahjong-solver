"""Tournament and posterior-quality evaluation utilities."""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass, field
from typing import Callable

from ..opponent_model import STRATEGY_MODES, StrategyPosteriorModel
from ..rules import seats_for
from ..stage import RoundStage
from ..session import GameSession
from .game import GameSimulator
from .model import Agent, GameResult, GameTrace, ObservedEvent


@dataclass(frozen=True)
class HiddenHandMetrics:
    observations: int
    tile_count_mse: float
    exact_count_log_loss: float
    conditional_resets: int


@dataclass(frozen=True)
class ActionPredictionMetrics:
    observations: int
    negative_log_likelihood: float
    posterior_uniform_negative_log_likelihood: float
    uniform_legal_negative_log_likelihood: float
    top_one_accuracy: float
    top_three_accuracy: float
    uniform_legal_top_one: float
    uniform_legal_top_three: float


@dataclass(frozen=True)
class StageAblationReport:
    games: int
    hidden_mse_with_stage: float
    hidden_mse_without_stage: float
    action_nll_with_stage: float
    action_nll_without_stage: float


@dataclass(frozen=True)
class PositionAblationReport:
    games: int
    hidden_mse_with_position: float
    hidden_mse_without_position: float
    action_nll_with_position: float
    action_nll_without_position: float
    hidden_mse_strong_position: float
    action_nll_strong_position: float


@dataclass(frozen=True)
class RouteMetrics:
    observations: int
    cross_entropy: float
    multiclass_brier: float
    top_one_accuracy: float


@dataclass(frozen=True)
class CalibrationBin:
    lower: float
    upper: float
    mean_probability: float
    empirical_rate: float
    count: int


@dataclass
class TournamentSummary:
    games: int
    player_count: int
    winner_counts: Counter[str] = field(default_factory=Counter)
    first_winner_counts: Counter[str] = field(default_factory=Counter)
    unfinished_counts: Counter[str] = field(default_factory=Counter)
    total_events: int = 0
    total_wall_remaining: int = 0

    @property
    def average_events(self) -> float:
        return self.total_events / self.games if self.games else 0.0

    @property
    def average_wall_remaining(self) -> float:
        return self.total_wall_remaining / self.games if self.games else 0.0


AgentFactory = Callable[[str, int], Agent]


class TournamentRunner:
    def __init__(
        self,
        agent_factory: AgentFactory,
        *,
        player_count: int = 4,
        dealer: str = "self",
        base_seed: int = 0,
    ):
        self.agent_factory = agent_factory
        self.player_count = player_count
        self.dealer = dealer
        self.base_seed = base_seed

    def run(self, games: int) -> tuple[TournamentSummary, list[GameResult]]:
        if games <= 0:
            raise ValueError("比赛局数必须为正数")
        summary = TournamentSummary(games=games, player_count=self.player_count)
        results: list[GameResult] = []
        seats = seats_for(self.player_count)
        for game_index in range(games):
            seed = self.base_seed + game_index
            agents = {
                seat: self.agent_factory(seat, seed * 100 + seat_index)
                for seat_index, seat in enumerate(seats)
            }
            result = GameSimulator(
                agents,
                player_count=self.player_count,
                dealer=self.dealer,
                seed=seed,
            ).play()
            results.append(result)
            summary.winner_counts.update(result.winners)
            if result.winners:
                summary.first_winner_counts[result.winners[0]] += 1
            summary.unfinished_counts.update(result.remaining_players)
            summary.total_events += result.events
            summary.total_wall_remaining += result.wall_remaining
        return summary, results


def evaluate_hidden_hand_posterior(
    trace: GameTrace,
    *,
    particles: int = 400,
    max_particles: int | None = None,
    seed: int = 0,
    max_events: int | None = None,
    use_stage_prior: bool = True,
    position_mode: str = "none",
    use_absence_evidence: bool = False,
) -> HiddenHandMetrics:
    """Replay public events and score inferred tile counts against ground truth."""
    if not trace.initial_hand:
        raise ValueError("轨迹缺少观察者初始手牌")
    session = GameSession(
        list(trace.initial_hand),
        trace.dealer,
        player_count=trace.player_count,
        particles=particles,
        max_particles=max_particles or particles * 4,
        seed=seed,
        position_mode=position_mode,
    )
    session.inference.use_absence_evidence = use_absence_evidence
    if not use_stage_prior:
        session.inference.stage_model.coefficients = {stage: 0.0 for stage in RoundStage}
    squared_error = 0.0
    exact_log_loss = 0.0
    observations = 0
    resets = 0

    for index, (observed, truth) in enumerate(zip(trace.observed, trace.truth, strict=True)):
        if max_events is not None and index >= max_events:
            break
        session.record(observed.event)
        if session.last_warning:
            resets += 1
        for seat, true_hand in truth.hands.items():
            if seat == trace.observer or seat not in session.inference.opponents:
                continue
            true_counts = Counter(true_hand)
            for tile in range(27):
                distribution = session.inference.tile_possession(seat, tile)
                predicted = sum(amount * probability for amount, probability in distribution.items())
                actual = true_counts[tile]
                squared_error += (predicted - actual) ** 2
                exact_probability = max(1e-12, distribution.get(actual, 0.0))
                exact_log_loss -= math.log(exact_probability)
                observations += 1

    return HiddenHandMetrics(
        observations=observations,
        tile_count_mse=squared_error / observations if observations else 0.0,
        exact_count_log_loss=exact_log_loss / observations if observations else 0.0,
        conditional_resets=resets,
    )


def evaluate_route_posterior(
    trace: GameTrace,
    target_seat: str,
    *,
    particles: int = 400,
    max_particles: int | None = None,
    seed: int = 0,
    max_events: int | None = None,
) -> RouteMetrics:
    """Score latent strategy probabilities against a labelled simulation agent."""
    if target_seat == trace.observer:
        raise ValueError("策略后验评估目标必须是对手")
    session = GameSession(
        list(trace.initial_hand),
        trace.dealer,
        player_count=trace.player_count,
        particles=particles,
        max_particles=max_particles or particles * 4,
        seed=seed,
    )
    cross_entropy = 0.0
    brier = 0.0
    correct = 0
    observations = 0
    pairs = zip(trace.observed, trace.truth, strict=True)
    for index, (observed, truth) in enumerate(pairs):
        if max_events is not None and index >= max_events:
            break
        session.record(observed.event)
        label = truth.strategies.get(target_seat)
        if label not in STRATEGY_MODES or target_seat not in session.inference.opponents:
            continue
        probabilities = session.inference.strategy_probabilities(target_seat)
        cross_entropy -= math.log(max(1e-12, probabilities[label]))
        brier += sum(
            (probabilities[mode] - float(mode == label)) ** 2
            for mode in STRATEGY_MODES
        )
        predicted = max(probabilities, key=probabilities.get)
        correct += int(predicted == label)
        observations += 1
    return RouteMetrics(
        observations=observations,
        cross_entropy=cross_entropy / observations if observations else 0.0,
        multiclass_brier=brier / observations if observations else 0.0,
        top_one_accuracy=correct / observations if observations else 0.0,
    )


def evaluate_action_predictions(
    trace: GameTrace,
    *,
    particles: int = 300,
    max_particles: int | None = None,
    seed: int = 0,
    max_events: int | None = None,
    strategy_model: StrategyPosteriorModel | None = None,
    use_stage_prior: bool = True,
    position_mode: str = "none",
    use_absence_evidence: bool = False,
) -> ActionPredictionMetrics:
    """Evaluate next-discard posterior predictions on an observed trace."""
    session = GameSession(
        list(trace.initial_hand),
        trace.dealer,
        player_count=trace.player_count,
        particles=particles,
        max_particles=max_particles or particles * 4,
        seed=seed,
        position_mode=position_mode,
    )
    session.inference.use_absence_evidence = use_absence_evidence
    if not use_stage_prior:
        session.inference.stage_model.coefficients = {stage: 0.0 for stage in RoundStage}
    if strategy_model is not None:
        session.inference.strategy_model = strategy_model
        for particle in session.inference.particles:
            particle.strategies = {
                seat: strategy_model.initial(particle.hands[seat], session.state, seat)
                for seat in session.inference.opponents
            }
    nll = 0.0
    posterior_uniform_nll = 0.0
    uniform_legal_nll = 0.0
    top_one = 0
    top_three = 0
    uniform_top_one = 0.0
    uniform_top_three = 0.0
    observations = 0
    for index, (observed, truth) in enumerate(zip(trace.observed, trace.truth, strict=True)):
        if max_events is not None and index >= max_events:
            break
        event = observed.event
        if event["type"] == "discard" and event["player"] != trace.observer:
            distribution = session.inference.predict_discard_distribution(
                event["player"],
                session.state,
            )
            uniform_distribution = session.inference.predict_uniform_discard_distribution(
                event["player"],
                session.state,
            )
            actual = event["tile"]
            probability = max(1e-12, distribution.get(actual, 0.0))
            uniform_probability = max(1e-12, uniform_distribution.get(actual, 0.0))
            nll -= math.log(probability)
            posterior_uniform_nll -= math.log(uniform_probability)
            ranking = sorted(distribution, key=distribution.get, reverse=True)
            top_one += int(bool(ranking) and ranking[0] == actual)
            top_three += int(actual in ranking[:3])

            true_hand_before = list(truth.hands[event["player"]]) + [actual]
            dingque = session.state.players[event["player"]].dingque
            if dingque:
                forced = {
                    tile for tile in true_hand_before
                    if tile // 9 == "mps".index(dingque)
                }
            else:
                forced = set()
            legal_count = len(forced or set(true_hand_before))
            uniform_legal_nll += math.log(max(1, legal_count))
            uniform_top_one += 1 / max(1, legal_count)
            uniform_top_three += min(1.0, 3 / max(1, legal_count))
            observations += 1
        session.record(event)
    return ActionPredictionMetrics(
        observations=observations,
        negative_log_likelihood=nll / observations if observations else 0.0,
        posterior_uniform_negative_log_likelihood=posterior_uniform_nll / observations if observations else 0.0,
        uniform_legal_negative_log_likelihood=uniform_legal_nll / observations if observations else 0.0,
        top_one_accuracy=top_one / observations if observations else 0.0,
        top_three_accuracy=top_three / observations if observations else 0.0,
        uniform_legal_top_one=uniform_top_one / observations if observations else 0.0,
        uniform_legal_top_three=uniform_top_three / observations if observations else 0.0,
    )


def brier_score(probabilities: list[float], outcomes: list[bool]) -> float:
    if len(probabilities) != len(outcomes) or not probabilities:
        raise ValueError("概率和结果必须等长且非空")
    return sum((probability - float(outcome)) ** 2 for probability, outcome in zip(probabilities, outcomes)) / len(outcomes)


def binary_log_loss(probabilities: list[float], outcomes: list[bool]) -> float:
    if len(probabilities) != len(outcomes) or not probabilities:
        raise ValueError("概率和结果必须等长且非空")
    total = 0.0
    for probability, outcome in zip(probabilities, outcomes):
        clipped = min(1 - 1e-12, max(1e-12, probability))
        total -= math.log(clipped if outcome else 1 - clipped)
    return total / len(outcomes)


def calibration_curve(
    probabilities: list[float],
    outcomes: list[bool],
    *,
    bins: int = 10,
) -> list[CalibrationBin]:
    if len(probabilities) != len(outcomes) or not probabilities:
        raise ValueError("概率和结果必须等长且非空")
    if bins <= 0:
        raise ValueError("分箱数量必须为正数")
    grouped: list[list[tuple[float, bool]]] = [[] for _ in range(bins)]
    for probability, outcome in zip(probabilities, outcomes):
        index = min(bins - 1, max(0, int(probability * bins)))
        grouped[index].append((probability, outcome))
    result: list[CalibrationBin] = []
    for index, values in enumerate(grouped):
        if not values:
            continue
        result.append(
            CalibrationBin(
                lower=index / bins,
                upper=(index + 1) / bins,
                mean_probability=sum(value[0] for value in values) / len(values),
                empirical_rate=sum(value[1] for value in values) / len(values),
                count=len(values),
            )
        )
    return result


def strip_position_observations(trace: GameTrace) -> GameTrace:
    stripped = GameTrace(
        observer=trace.observer,
        player_count=trace.player_count,
        dealer=trace.dealer,
        initial_hand=trace.initial_hand,
    )
    stripped.observed = []
    for observed in trace.observed:
        event = dict(observed.event)
        event.pop("insert", None)
        event.pop("slot", None)
        stripped.observed.append(ObservedEvent(observed.index, event))
    stripped.truth = trace.truth.copy()
    return stripped


def evaluate_position_ablation(
    traces: list[GameTrace],
    *,
    particles: int = 100,
    max_events: int = 20,
    seed: int = 0,
) -> PositionAblationReport:
    if not traces:
        raise ValueError("位置消融轨迹不能为空")
    hidden_with = []
    hidden_without = []
    hidden_strong = []
    action_with = []
    action_without = []
    action_strong = []
    for index, trace in enumerate(traces):
        common = dict(
            particles=particles,
            max_particles=particles * 3,
            seed=seed + index,
            max_events=max_events,
        )
        hidden_with.append(
            evaluate_hidden_hand_posterior(trace, position_mode="weak", **common).tile_count_mse
        )
        hidden_without.append(
            evaluate_hidden_hand_posterior(trace, position_mode="none", **common).tile_count_mse
        )
        hidden_strong.append(
            evaluate_hidden_hand_posterior(trace, position_mode="strong", **common).tile_count_mse
        )
        action_with.append(
            evaluate_action_predictions(trace, position_mode="weak", **common).negative_log_likelihood
        )
        action_without.append(
            evaluate_action_predictions(trace, position_mode="none", **common).negative_log_likelihood
        )
        action_strong.append(
            evaluate_action_predictions(trace, position_mode="strong", **common).negative_log_likelihood
        )

    def mean(values):
        return sum(values) / len(values)

    return PositionAblationReport(
        games=len(traces),
        hidden_mse_with_position=mean(hidden_with),
        hidden_mse_without_position=mean(hidden_without),
        action_nll_with_position=mean(action_with),
        action_nll_without_position=mean(action_without),
        hidden_mse_strong_position=mean(hidden_strong),
        action_nll_strong_position=mean(action_strong),
    )


def evaluate_stage_ablation(
    traces: list[GameTrace],
    *,
    particles: int = 100,
    max_events: int = 40,
    seed: int = 0,
) -> StageAblationReport:
    if not traces:
        raise ValueError("阶段消融轨迹不能为空")
    hidden_with = []
    hidden_without = []
    action_with = []
    action_without = []
    for index, trace in enumerate(traces):
        common = dict(
            particles=particles,
            max_particles=particles * 3,
            seed=seed + index,
            max_events=max_events,
        )
        hidden_with.append(
            evaluate_hidden_hand_posterior(trace, use_stage_prior=True, **common).tile_count_mse
        )
        hidden_without.append(
            evaluate_hidden_hand_posterior(trace, use_stage_prior=False, **common).tile_count_mse
        )
        action_with.append(
            evaluate_action_predictions(trace, use_stage_prior=True, **common).negative_log_likelihood
        )
        action_without.append(
            evaluate_action_predictions(trace, use_stage_prior=False, **common).negative_log_likelihood
        )

    def mean(values):
        return sum(values) / len(values)

    return StageAblationReport(
        games=len(traces),
        hidden_mse_with_stage=mean(hidden_with),
        hidden_mse_without_stage=mean(hidden_without),
        action_nll_with_stage=mean(action_with),
        action_nll_without_stage=mean(action_without),
    )
