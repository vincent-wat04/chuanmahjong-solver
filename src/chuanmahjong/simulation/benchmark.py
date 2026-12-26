"""Reproducible model-ablation and closed-loop simulation benchmark."""

from __future__ import annotations

import argparse
import json
import math
import random
from dataclasses import asdict, dataclass

from .agents import (
    BayesianSolverAgent,
    EfficiencyAgent,
    HybridSolverAgent,
    LookaheadAgent,
    RouteMixtureAgent,
)
from .evaluation import (
    evaluate_action_predictions,
    evaluate_hidden_hand_posterior,
    evaluate_route_posterior,
)
from .game import GameSimulator


@dataclass(frozen=True)
class BenchmarkReport:
    games: int
    player_count: int
    hidden_tile_mse: float
    hidden_exact_log_loss: float
    route_cross_entropy: float
    route_brier: float
    route_top_one: float
    action_negative_log_likelihood: float
    posterior_uniform_action_nll: float
    uniform_legal_action_nll: float
    action_top_one: float
    action_top_three: float
    efficiency_self_win_rate: float
    bayesian_self_win_rate: float
    efficiency_first_win_rate: float
    bayesian_first_win_rate: float
    efficiency_deal_ins_per_game: float
    bayesian_deal_ins_per_game: float
    efficiency_average_net_score: float
    bayesian_average_net_score: float
    efficiency_worst_quintile_score: float
    bayesian_worst_quintile_score: float
    bayesian_minus_efficiency_net_score: float
    paired_net_score_ci_low: float
    paired_net_score_ci_high: float


def _opponents(seed: int):
    return {
        "right": RouteMixtureAgent(seed=seed + 1),
        "left": LookaheadAgent(seed=seed + 2, samples=16),
    }


def run_benchmark(
    *,
    games: int = 5,
    player_count: int = 3,
    particles: int = 200,
    seed: int = 900,
    metric_events: int = 30,
    solver_rollouts: int = 12,
) -> BenchmarkReport:
    if player_count != 3:
        raise ValueError("当前标准 benchmark 固定三人模式以控制运行成本")
    hidden_metrics = []
    route_metrics = []
    action_metrics = []
    efficiency_wins = 0
    bayesian_wins = 0
    efficiency_first = 0
    bayesian_first = 0
    efficiency_deal_ins = 0
    bayesian_deal_ins = 0
    efficiency_scores: list[int] = []
    bayesian_scores: list[int] = []

    for index in range(games):
        game_seed = seed + index
        observed_agents = {
            "self": EfficiencyAgent(seed=game_seed + 10),
            **_opponents(game_seed + 20),
        }
        observed = GameSimulator(observed_agents, player_count=3, seed=game_seed).play()
        hidden_metrics.append(
            evaluate_hidden_hand_posterior(
                observed.trace,
                particles=particles,
                max_particles=particles * 3,
                seed=game_seed + 30,
                max_events=metric_events,
            )
        )
        route_metrics.append(
            evaluate_route_posterior(
                observed.trace,
                "right",
                particles=particles,
                max_particles=particles * 3,
                seed=game_seed + 31,
                max_events=metric_events,
            )
        )
        action_metrics.append(
            evaluate_action_predictions(
                observed.trace,
                particles=particles,
                max_particles=particles * 3,
                seed=game_seed + 32,
                max_events=metric_events,
            )
        )

        efficiency_result = GameSimulator(
            {
                "self": EfficiencyAgent(seed=game_seed + 40),
                **_opponents(game_seed + 50),
            },
            player_count=3,
            seed=game_seed,
        ).play()
        bayesian_result = GameSimulator(
            {
                "self": BayesianSolverAgent(
                    seed=game_seed + 40,
                    particles=particles,
                    max_particles=particles * 3,
                    rollouts=solver_rollouts,
                    horizon=3,
                ),
                **_opponents(game_seed + 50),
            },
            player_count=3,
            seed=game_seed,
        ).play()
        efficiency_wins += int("self" in efficiency_result.winners)
        bayesian_wins += int("self" in bayesian_result.winners)
        efficiency_first += int(bool(efficiency_result.winners) and efficiency_result.winners[0] == "self")
        bayesian_first += int(bool(bayesian_result.winners) and bayesian_result.winners[0] == "self")
        efficiency_deal_ins += dict(efficiency_result.deal_ins).get("self", 0)
        bayesian_deal_ins += dict(bayesian_result.deal_ins).get("self", 0)
        efficiency_scores.append(dict(efficiency_result.net_scores)["self"])
        bayesian_scores.append(dict(bayesian_result.net_scores)["self"])

    def mean(values):
        return sum(values) / len(values) if values else 0.0

    def worst_quintile(values):
        if not values:
            return 0.0
        count = max(1, math.ceil(len(values) * 0.20))
        return mean(sorted(values)[:count])

    score_differences = [
        bayesian - efficiency
        for efficiency, bayesian in zip(efficiency_scores, bayesian_scores)
    ]
    ci_low, ci_high = paired_bootstrap_interval(
        score_differences,
        samples=2000,
        seed=seed + 999_999,
    )
    return BenchmarkReport(
        games=games,
        player_count=player_count,
        hidden_tile_mse=mean([metric.tile_count_mse for metric in hidden_metrics]),
        hidden_exact_log_loss=mean([metric.exact_count_log_loss for metric in hidden_metrics]),
        route_cross_entropy=mean([metric.cross_entropy for metric in route_metrics]),
        route_brier=mean([metric.multiclass_brier for metric in route_metrics]),
        route_top_one=mean([metric.top_one_accuracy for metric in route_metrics]),
        action_negative_log_likelihood=mean(
            [metric.negative_log_likelihood for metric in action_metrics]
        ),
        posterior_uniform_action_nll=mean(
            [metric.posterior_uniform_negative_log_likelihood for metric in action_metrics]
        ),
        uniform_legal_action_nll=mean(
            [metric.uniform_legal_negative_log_likelihood for metric in action_metrics]
        ),
        action_top_one=mean([metric.top_one_accuracy for metric in action_metrics]),
        action_top_three=mean([metric.top_three_accuracy for metric in action_metrics]),
        efficiency_self_win_rate=efficiency_wins / games,
        bayesian_self_win_rate=bayesian_wins / games,
        efficiency_first_win_rate=efficiency_first / games,
        bayesian_first_win_rate=bayesian_first / games,
        efficiency_deal_ins_per_game=efficiency_deal_ins / games,
        bayesian_deal_ins_per_game=bayesian_deal_ins / games,
        efficiency_average_net_score=mean(efficiency_scores),
        bayesian_average_net_score=mean(bayesian_scores),
        efficiency_worst_quintile_score=worst_quintile(efficiency_scores),
        bayesian_worst_quintile_score=worst_quintile(bayesian_scores),
        bayesian_minus_efficiency_net_score=mean(score_differences),
        paired_net_score_ci_low=ci_low,
        paired_net_score_ci_high=ci_high,
    )



@dataclass(frozen=True)
class HybridBenchmarkReport:
    games: int
    efficiency_win_rate: float
    bayesian_win_rate: float
    hybrid_win_rate: float
    efficiency_first_rate: float
    bayesian_first_rate: float
    hybrid_first_rate: float
    efficiency_deal_ins: float
    bayesian_deal_ins: float
    hybrid_deal_ins: float
    efficiency_average_score: float
    bayesian_average_score: float
    hybrid_average_score: float
    efficiency_worst_quintile: float
    bayesian_worst_quintile: float
    hybrid_worst_quintile: float
    bayesian_minus_efficiency: float
    hybrid_minus_efficiency: float
    bayesian_ci: tuple[float, float]
    hybrid_ci: tuple[float, float]
    hybrid_override_rate: float


def run_hybrid_benchmark(
    *,
    games: int = 20,
    particles: int = 100,
    rollouts: int = 12,
    confidence_z: float = 1.64,
    seed: int = 10_000,
) -> HybridBenchmarkReport:
    records = {name: [] for name in ("efficiency", "bayesian", "hybrid")}
    hybrid_decisions = 0
    hybrid_overrides = 0
    for index in range(games):
        game_seed = seed + index
        agent_builders = {
            "efficiency": lambda: EfficiencyAgent(seed=game_seed + 40),
            "bayesian": lambda: BayesianSolverAgent(
                seed=game_seed + 40,
                particles=particles,
                max_particles=particles * 3,
                rollouts=rollouts,
                horizon=4,
                opponent_action_limit=4,
            ),
            "hybrid": lambda: HybridSolverAgent(
                seed=game_seed + 40,
                particles=particles,
                max_particles=particles * 3,
                rollouts=rollouts,
                horizon=4,
                opponent_action_limit=4,
                confidence_z=confidence_z,
            ),
        }
        for name, builder in agent_builders.items():
            self_agent = builder()
            result = GameSimulator(
                {"self": self_agent, **_opponents(game_seed + 50)},
                player_count=3,
                seed=game_seed,
            ).play()
            records[name].append(result)
            if name == "hybrid":
                hybrid_decisions += self_agent.decisions
                hybrid_overrides += self_agent.overrides

    def values(name: str, extractor):
        return [extractor(result) for result in records[name]]

    def mean(items):
        return sum(items) / len(items)

    def score(result):
        return dict(result.net_scores)["self"]

    def worst(items):
        count = max(1, math.ceil(len(items) * 0.20))
        return mean(sorted(items)[:count])

    efficiency_scores = values("efficiency", score)
    bayesian_scores = values("bayesian", score)
    hybrid_scores = values("hybrid", score)
    bayesian_differences = [
        candidate - baseline
        for baseline, candidate in zip(efficiency_scores, bayesian_scores)
    ]
    hybrid_differences = [
        candidate - baseline
        for baseline, candidate in zip(efficiency_scores, hybrid_scores)
    ]
    return HybridBenchmarkReport(
        games=games,
        efficiency_win_rate=mean(values("efficiency", lambda result: float("self" in result.winners))),
        bayesian_win_rate=mean(values("bayesian", lambda result: float("self" in result.winners))),
        hybrid_win_rate=mean(values("hybrid", lambda result: float("self" in result.winners))),
        efficiency_first_rate=mean(values("efficiency", lambda result: float(bool(result.winners) and result.winners[0] == "self"))),
        bayesian_first_rate=mean(values("bayesian", lambda result: float(bool(result.winners) and result.winners[0] == "self"))),
        hybrid_first_rate=mean(values("hybrid", lambda result: float(bool(result.winners) and result.winners[0] == "self"))),
        efficiency_deal_ins=mean(values("efficiency", lambda result: dict(result.deal_ins).get("self", 0))),
        bayesian_deal_ins=mean(values("bayesian", lambda result: dict(result.deal_ins).get("self", 0))),
        hybrid_deal_ins=mean(values("hybrid", lambda result: dict(result.deal_ins).get("self", 0))),
        efficiency_average_score=mean(efficiency_scores),
        bayesian_average_score=mean(bayesian_scores),
        hybrid_average_score=mean(hybrid_scores),
        efficiency_worst_quintile=worst(efficiency_scores),
        bayesian_worst_quintile=worst(bayesian_scores),
        hybrid_worst_quintile=worst(hybrid_scores),
        bayesian_minus_efficiency=mean(bayesian_differences),
        hybrid_minus_efficiency=mean(hybrid_differences),
        bayesian_ci=paired_bootstrap_interval(bayesian_differences, seed=seed + 1_000_000),
        hybrid_ci=paired_bootstrap_interval(hybrid_differences, seed=seed + 2_000_000),
        hybrid_override_rate=hybrid_overrides / hybrid_decisions if hybrid_decisions else 0.0,
    )


@dataclass(frozen=True)
class PositionDecisionReport:
    games: int
    with_position_average_score: float
    without_position_average_score: float
    strong_position_average_score: float
    paired_score_difference: float
    paired_score_ci: tuple[float, float]
    strong_paired_score_difference: float
    strong_paired_score_ci: tuple[float, float]
    with_position_win_rate: float
    without_position_win_rate: float
    strong_position_win_rate: float
    with_position_deal_ins: float
    without_position_deal_ins: float
    strong_position_deal_ins: float
    with_position_override_rate: float
    without_position_override_rate: float
    strong_position_override_rate: float


def run_position_decision_benchmark(
    *,
    games: int = 20,
    particles: int = 100,
    rollouts: int = 8,
    seed: int = 20_000,
) -> PositionDecisionReport:
    with_results = []
    without_results = []
    strong_results = []
    with_decisions = with_overrides = 0
    without_decisions = without_overrides = 0
    strong_decisions = strong_overrides = 0
    for index in range(games):
        game_seed = seed + index
        with_agent = HybridSolverAgent(
            seed=game_seed + 40,
            particles=particles,
            max_particles=particles * 3,
            rollouts=rollouts,
            horizon=4,
            opponent_action_limit=4,
            use_position_information=True,
            position_mode="weak",
        )
        without_agent = HybridSolverAgent(
            seed=game_seed + 40,
            particles=particles,
            max_particles=particles * 3,
            rollouts=rollouts,
            horizon=4,
            opponent_action_limit=4,
            use_position_information=False,
            position_mode="none",
        )
        strong_agent = HybridSolverAgent(
            seed=game_seed + 40,
            particles=particles,
            max_particles=particles * 3,
            rollouts=rollouts,
            horizon=4,
            opponent_action_limit=4,
            use_position_information=True,
            position_mode="strong",
        )
        with_results.append(
            GameSimulator(
                {"self": with_agent, **_opponents(game_seed + 50)},
                player_count=3,
                seed=game_seed,
            ).play()
        )
        without_results.append(
            GameSimulator(
                {"self": without_agent, **_opponents(game_seed + 50)},
                player_count=3,
                seed=game_seed,
            ).play()
        )
        strong_results.append(
            GameSimulator(
                {"self": strong_agent, **_opponents(game_seed + 50)},
                player_count=3,
                seed=game_seed,
            ).play()
        )
        with_decisions += with_agent.decisions
        with_overrides += with_agent.overrides
        without_decisions += without_agent.decisions
        without_overrides += without_agent.overrides
        strong_decisions += strong_agent.decisions
        strong_overrides += strong_agent.overrides

    with_scores = [dict(result.net_scores)["self"] for result in with_results]
    without_scores = [dict(result.net_scores)["self"] for result in without_results]
    strong_scores = [dict(result.net_scores)["self"] for result in strong_results]
    differences = [left - right for left, right in zip(with_scores, without_scores)]
    strong_differences = [left - right for left, right in zip(strong_scores, without_scores)]

    def mean(values):
        return sum(values) / len(values)

    return PositionDecisionReport(
        games=games,
        with_position_average_score=mean(with_scores),
        without_position_average_score=mean(without_scores),
        strong_position_average_score=mean(strong_scores),
        paired_score_difference=mean(differences),
        paired_score_ci=paired_bootstrap_interval(differences, seed=seed + 3_000_000),
        strong_paired_score_difference=mean(strong_differences),
        strong_paired_score_ci=paired_bootstrap_interval(
            strong_differences, seed=seed + 4_000_000
        ),
        with_position_win_rate=mean([float("self" in result.winners) for result in with_results]),
        without_position_win_rate=mean([float("self" in result.winners) for result in without_results]),
        strong_position_win_rate=mean([float("self" in result.winners) for result in strong_results]),
        with_position_deal_ins=mean([dict(result.deal_ins).get("self", 0) for result in with_results]),
        without_position_deal_ins=mean([dict(result.deal_ins).get("self", 0) for result in without_results]),
        strong_position_deal_ins=mean([dict(result.deal_ins).get("self", 0) for result in strong_results]),
        with_position_override_rate=with_overrides / with_decisions if with_decisions else 0.0,
        without_position_override_rate=without_overrides / without_decisions if without_decisions else 0.0,
        strong_position_override_rate=strong_overrides / strong_decisions if strong_decisions else 0.0,
    )

def paired_bootstrap_interval(
    differences: list[float],
    *,
    samples: int = 2000,
    confidence: float = 0.95,
    seed: int = 0,
) -> tuple[float, float]:
    if not differences:
        return 0.0, 0.0
    rng = random.Random(seed)
    means = []
    for _ in range(samples):
        draw = [rng.choice(differences) for _ in differences]
        means.append(sum(draw) / len(draw))
    means.sort()
    tail = (1 - confidence) / 2
    low_index = max(0, min(len(means) - 1, int(tail * len(means))))
    high_index = max(0, min(len(means) - 1, int((1 - tail) * len(means)) - 1))
    return means[low_index], means[high_index]


def main() -> None:
    parser = argparse.ArgumentParser(description="Run reproducible Sichuan Mahjong model benchmark")
    parser.add_argument("--games", type=int, default=5)
    parser.add_argument("--particles", type=int, default=200)
    parser.add_argument("--seed", type=int, default=900)
    parser.add_argument("--metric-events", type=int, default=30)
    parser.add_argument("--solver-rollouts", type=int, default=12)
    arguments = parser.parse_args()
    report = run_benchmark(
        games=arguments.games,
        particles=arguments.particles,
        seed=arguments.seed,
        metric_events=arguments.metric_events,
        solver_rollouts=arguments.solver_rollouts,
    )
    print(json.dumps(asdict(report), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
