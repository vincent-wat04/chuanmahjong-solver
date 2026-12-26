"""Counterfactual oracle decision-regret evaluation."""

from __future__ import annotations

import random
from dataclasses import dataclass

from ..hand import effective_tiles, steps_to_ready
from ..inference import Particle
from ..opponent_model import STRATEGY_MODES
from ..rollout import PosteriorRolloutEngine, RolloutConfig
from ..session import GameSession
from ..strategy import StrategyEngine
from ..tiles import tile_suit
from .model import GameTrace


@dataclass(frozen=True)
class DecisionRegret:
    event_index: int
    actual_action: int
    efficiency_action: int
    bayesian_action: int
    oracle_action: int
    oracle_values: dict[int, float]
    actual_regret: float
    efficiency_regret: float
    bayesian_regret: float


@dataclass(frozen=True)
class RegretReport:
    decisions: tuple[DecisionRegret, ...]
    actual_mean_regret: float
    efficiency_mean_regret: float
    bayesian_mean_regret: float
    bayesian_oracle_match_rate: float


def evaluate_oracle_regret(
    trace: GameTrace,
    *,
    max_decisions: int = 5,
    particles: int = 200,
    model_rollouts: int = 12,
    oracle_rollouts: int = 120,
    horizon: int = 6,
    opponent_action_limit: int = 6,
    seed: int = 0,
) -> RegretReport:
    session = GameSession(
        list(trace.initial_hand),
        trace.dealer,
        player_count=trace.player_count,
        particles=particles,
        max_particles=particles * 4,
        seed=seed,
    )
    results: list[DecisionRegret] = []
    random_source = random.Random(seed)

    for observed, truth in zip(trace.observed, trace.truth, strict=True):
        event = observed.event
        if (
            event["type"] == "discard"
            and event["player"] == trace.observer
            and len(results) < max_decisions
        ):
            state = session.state
            candidates = _legal_discards(state.own.hand, state.own.dingque)
            if len(candidates) > 1:
                efficiency_action = _efficiency_action(state, candidates)
                bayesian_action = StrategyEngine(
                    session.inference,
                    seed=random_source.randrange(1 << 30),
                ).recommend_discards(
                    state,
                    rollout_count=model_rollouts,
                    horizon=horizon,
                    opponent_action_limit=opponent_action_limit,
                )[0].tile
                true_particle = _truth_particle(trace, truth, event["tile"])
                rollout_engine = PosteriorRolloutEngine(session.inference)
                common_seeds = [random_source.randrange(1 << 63) for _ in range(oracle_rollouts)]
                oracle_values: dict[int, float] = {}
                for candidate in candidates:
                    hand_after = state.own.hand.copy()
                    hand_after.remove(candidate)
                    scores = [
                        rollout_engine.simulate_candidate(
                            state,
                            hand_after,
                            candidate,
                            true_particle,
                            seed=rollout_seed,
                            config=RolloutConfig(
                                horizon=horizon,
                                opponent_action_limit=opponent_action_limit,
                            ),
                        ).net_score
                        for rollout_seed in common_seeds
                    ]
                    oracle_values[candidate] = sum(scores) / len(scores)
                oracle_action = max(oracle_values, key=oracle_values.get)
                best = oracle_values[oracle_action]
                actual = event["tile"]
                results.append(
                    DecisionRegret(
                        event_index=observed.index,
                        actual_action=actual,
                        efficiency_action=efficiency_action,
                        bayesian_action=bayesian_action,
                        oracle_action=oracle_action,
                        oracle_values=oracle_values,
                        actual_regret=best - oracle_values.get(actual, best),
                        efficiency_regret=best - oracle_values[efficiency_action],
                        bayesian_regret=best - oracle_values[bayesian_action],
                    )
                )
        session.record(event)
        if len(results) >= max_decisions:
            break

    def mean(values):
        return sum(values) / len(values) if values else 0.0

    return RegretReport(
        decisions=tuple(results),
        actual_mean_regret=mean([result.actual_regret for result in results]),
        efficiency_mean_regret=mean([result.efficiency_regret for result in results]),
        bayesian_mean_regret=mean([result.bayesian_regret for result in results]),
        bayesian_oracle_match_rate=mean(
            [float(result.bayesian_action == result.oracle_action) for result in results]
        ),
    )


def _truth_particle(trace: GameTrace, truth, discarded_tile: int) -> Particle:
    hands = {
        seat: list(hand)
        for seat, hand in truth.hands.items()
        if seat != trace.observer
    }
    strategies: dict[str, dict[str, float]] = {}
    for seat in hands:
        label = truth.strategies.get(seat, "flexible")
        if label not in STRATEGY_MODES:
            label = "flexible"
        strategies[seat] = {
            mode: float(mode == label)
            for mode in STRATEGY_MODES
        }
    return Particle(
        hands=hands,
        wall=list(truth.wall),
        weight=1.0,
        strategies=strategies,
    )


def _legal_discards(hand: list[int], dingque: str | None) -> list[int]:
    candidates = sorted(set(hand))
    if dingque:
        forced = [tile for tile in candidates if tile_suit(tile) == dingque]
        if forced:
            return forced
    return candidates


def _efficiency_action(state, candidates: list[int]) -> int:
    availability = [max(0, 4 - count) for count in state.visible_counts()]
    ranked = []
    for tile in candidates:
        reduced = state.own.hand.copy()
        reduced.remove(tile)
        distance = steps_to_ready(reduced, state.own.open_meld_count)
        useful = effective_tiles(
            reduced,
            state.own.open_meld_count,
            availability,
            dingque=state.own.dingque,
        )
        ranked.append((distance, -sum(useful.values()), tile))
    return min(ranked)[2]
