"""Reproducible model-ablation and closed-loop simulation benchmark."""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import asdict, dataclass

from .agents import (
    BayesianSolverAgent,
    EfficiencyAgent,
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
                    rollouts=4,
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
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Run reproducible Sichuan Mahjong model benchmark")
    parser.add_argument("--games", type=int, default=5)
    parser.add_argument("--particles", type=int, default=200)
    parser.add_argument("--seed", type=int, default=900)
    parser.add_argument("--metric-events", type=int, default=30)
    arguments = parser.parse_args()
    report = run_benchmark(
        games=arguments.games,
        particles=arguments.particles,
        seed=arguments.seed,
        metric_events=arguments.metric_events,
    )
    print(json.dumps(asdict(report), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
