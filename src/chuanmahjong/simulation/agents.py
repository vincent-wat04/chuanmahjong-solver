"""Simulation agents with strict information-set inputs."""

from __future__ import annotations

import math
import random
from collections import Counter

from ..hand import effective_tiles, steps_to_ready
from ..session import GameSession
from ..strategy import StrategyEngine
from ..tiles import tile_suit, to_counts
from .model import AgentView


class BaseAgent:
    """Safe defaults: accept wins, skip optional gangs, and pass other calls."""

    def choose_dingque(self, view: AgentView) -> str:
        counts = {suit: sum(tile_suit(tile) == suit for tile in view.hand) for suit in "mps"}
        return min(counts, key=lambda suit: (counts[suit], suit))

    def choose_discard(self, view: AgentView) -> int:
        raise NotImplementedError

    def choose_response(
        self,
        view: AgentView,
        tile: int,
        source: str,
        legal_actions: tuple[str, ...],
    ) -> str:
        return "hu" if "hu" in legal_actions else "pass"

    def choose_concealed_gang(self, view: AgentView, candidates: tuple[int, ...]) -> int | None:
        return None

    def choose_self_hu(self, view: AgentView) -> bool:
        return True

    def strategy_label(self) -> str:
        return "flexible"

    def layout_hypothesis(self) -> str:
        return "mps:asc"


class RandomLegalAgent(BaseAgent):
    """Uniform legal baseline used to validate rules and information isolation."""

    def __init__(self, seed: int = 0, call_probability: float = 0.35):
        self.random = random.Random(seed)
        self.call_probability = call_probability

    def choose_dingque(self, view: AgentView) -> str:
        return self.random.choice(tuple("mps"))

    def choose_discard(self, view: AgentView) -> int:
        legal_tiles = [int(action.split(":", 1)[1]) for action in view.legal_actions if action.startswith("discard:")]
        if not legal_tiles:
            raise ValueError("没有合法弃牌")
        return self.random.choice(legal_tiles)

    def choose_response(
        self,
        view: AgentView,
        tile: int,
        source: str,
        legal_actions: tuple[str, ...],
    ) -> str:
        if "hu" in legal_actions:
            return "hu"
        calls = [action for action in legal_actions if action != "pass"]
        if calls and self.random.random() < self.call_probability:
            return self.random.choice(calls)
        return "pass"

    def choose_concealed_gang(self, view: AgentView, candidates: tuple[int, ...]) -> int | None:
        if candidates and self.random.random() < self.call_probability / 2:
            return self.random.choice(candidates)
        return None

    def strategy_label(self) -> str:
        return "random"

    def layout_hypothesis(self) -> str:
        return "random"


def _legal_discard_tiles(view: AgentView) -> list[int]:
    return [
        int(action.split(":", 1)[1])
        for action in view.legal_actions
        if action.startswith("discard:")
    ]


def _public_counts(view: AgentView) -> list[int]:
    counts = [0] * 27
    for player in view.players:
        for tile in player.discards:
            counts[tile] += 1
        for kind, tile, source in player.melds:
            disclosed_from_hand = {
                "peng": 2 if source else 3,
                "ming_gang": 3,
                "an_gang": 4,
                "add_gang": 3 if source else 4,
            }[kind]
            counts[tile] += disclosed_from_hand
    return counts


def _expected_wall_counts(view: AgentView) -> list[float]:
    public = _public_counts(view)
    own = to_counts(view.hand)
    remaining = [max(0, 4 - public[tile] - own[tile]) for tile in range(27)]
    unseen = sum(remaining)
    if unseen <= 0:
        return [0.0] * 27
    return [count * view.wall_remaining / unseen for count in remaining]


def _route_shape_score(hand: list[int], route: str, open_melds: int) -> float:
    counts = to_counts(hand)
    if route.startswith("pure_"):
        suit = route[-1]
        target = sum(tile_suit(tile) == suit for tile in hand)
        off_suit = len(hand) - target
        return 2.5 * target - 4.0 * off_suit
    if route == "seven_pairs":
        if open_melds:
            return -100.0
        pairs = sum(count // 2 for count in counts)
        singles = sum(count % 2 for count in counts)
        roots = sum(count // 4 for count in counts)
        return 7.0 * pairs + 2.5 * roots - 0.6 * singles
    if route == "all_pongs":
        triplets = sum(count // 3 for count in counts)
        pairs = sum(1 for count in counts if count >= 2)
        return 8.0 * (triplets + open_melds) + 3.0 * pairs
    return 0.0


class EfficiencyAgent(BaseAgent):
    """Deterministic whole-hand efficiency baseline independent of latent routes."""

    def __init__(self, seed: int = 0, noise: float = 0.0):
        self.random = random.Random(seed)
        self.noise = noise

    def choose_discard(self, view: AgentView) -> int:
        legal = _legal_discard_tiles(view)
        availability = _expected_wall_counts(view)
        open_melds = len(view.own.melds)
        ranked: list[tuple[float, int]] = []
        for tile in legal:
            reduced = list(view.hand)
            reduced.remove(tile)
            distance = steps_to_ready(reduced, open_melds)
            useful = effective_tiles(
                reduced,
                open_melds,
                availability,
                dingque=view.own.dingque,
            )
            score = -100.0 * distance + 2.0 * sum(useful.values())
            score += self.random.uniform(-self.noise, self.noise)
            ranked.append((score, -tile))
        return -max(ranked)[1]

    def choose_response(
        self,
        view: AgentView,
        tile: int,
        source: str,
        legal_actions: tuple[str, ...],
    ) -> str:
        if "hu" in legal_actions:
            return "hu"
        hand = list(view.hand)
        open_melds = len(view.own.melds)
        before = steps_to_ready(hand, open_melds)
        if "gang" in legal_actions:
            reduced = hand.copy()
            for _ in range(3):
                reduced.remove(tile)
            if steps_to_ready(reduced, open_melds + 1) <= before:
                return "gang"
        if "peng" in legal_actions:
            reduced = hand.copy()
            for _ in range(2):
                reduced.remove(tile)
            if steps_to_ready(reduced, open_melds + 1) < before:
                return "peng"
        return "pass"

    def choose_concealed_gang(self, view: AgentView, candidates: tuple[int, ...]) -> int | None:
        return candidates[0] if candidates else None

    def strategy_label(self) -> str:
        return "efficiency"


class RouteMixtureAgent(EfficiencyAgent):
    """Agent with an observable ground-truth, dynamically switching strategy mode."""

    ROUTES = ("flexible", "fast", "pure_m", "pure_p", "pure_s", "seven_pairs", "all_pongs")

    def __init__(
        self,
        seed: int = 0,
        *,
        persistence: float = 2.0,
        temperature: float = 1.4,
        noise: float = 0.15,
    ):
        super().__init__(seed=seed, noise=noise)
        self.persistence = persistence
        self.temperature = temperature
        self.route = "flexible"
        self.layout = (
            "mps:asc", "msp:desc", "pms:asc", "psm:desc", "smp:asc", "spm:desc"
        )[seed % 6]

    def _update_route(self, view: AgentView) -> None:
        hand = list(view.hand)
        open_melds = len(view.own.melds)
        base_distance = steps_to_ready(hand, open_melds)
        values: dict[str, float] = {}
        for route in self.ROUTES:
            value = _route_shape_score(hand, route, open_melds)
            if route == "fast":
                value = -5.0 * base_distance
            elif route == "flexible":
                value = -2.5 * base_distance + 1.0
            if route == self.route:
                value += self.persistence
            values[route] = value
        peak = max(values.values())
        weights = [math.exp((values[route] - peak) / self.temperature) for route in self.ROUTES]
        self.route = self.random.choices(self.ROUTES, weights=weights, k=1)[0]

    def choose_dingque(self, view: AgentView) -> str:
        self._update_route(view)
        if self.route.startswith("pure_"):
            target = self.route[-1]
            alternatives = [suit for suit in "mps" if suit != target]
            return min(alternatives, key=lambda suit: sum(tile_suit(tile) == suit for tile in view.hand))
        return super().choose_dingque(view)

    def choose_discard(self, view: AgentView) -> int:
        self._update_route(view)
        legal = _legal_discard_tiles(view)
        availability = _expected_wall_counts(view)
        open_melds = len(view.own.melds)
        ranked: list[tuple[float, int]] = []
        for tile in legal:
            reduced = list(view.hand)
            reduced.remove(tile)
            distance = steps_to_ready(reduced, open_melds)
            useful = effective_tiles(reduced, open_melds, availability, dingque=view.own.dingque)
            fast_value = -35.0 * distance + 1.5 * sum(useful.values())
            route_value = _route_shape_score(reduced, self.route, open_melds)
            if self.route == "fast":
                route_value = fast_value
            elif self.route == "flexible":
                route_value = 0.8 * fast_value + 0.2 * max(
                    _route_shape_score(reduced, route, open_melds)
                    for route in ("pure_m", "pure_p", "pure_s", "seven_pairs", "all_pongs")
                )
            score = route_value + self.random.uniform(-self.noise, self.noise)
            ranked.append((score, -tile))
        return -max(ranked)[1]

    def choose_response(
        self,
        view: AgentView,
        tile: int,
        source: str,
        legal_actions: tuple[str, ...],
    ) -> str:
        self._update_route(view)
        if "hu" in legal_actions:
            # Value routes occasionally pass a small immediate win.
            if self.route in {"pure_m", "pure_p", "pure_s", "seven_pairs", "all_pongs"}:
                if self.random.random() < 0.18:
                    return "pass"
            return "hu"
        if self.route == "seven_pairs":
            return "pass"
        if self.route.startswith("pure_") and tile_suit(tile) != self.route[-1]:
            return "pass"
        if self.route == "all_pongs":
            if "gang" in legal_actions:
                return "gang"
            if "peng" in legal_actions:
                return "peng"
        return super().choose_response(view, tile, source, legal_actions)

    def strategy_label(self) -> str:
        return self.route

    def layout_hypothesis(self) -> str:
        return self.layout


class LookaheadAgent(EfficiencyAgent):
    """Independent one-step stochastic lookahead baseline."""

    def __init__(self, seed: int = 0, samples: int = 48):
        super().__init__(seed=seed)
        self.samples = samples

    def choose_discard(self, view: AgentView) -> int:
        legal = _legal_discard_tiles(view)
        expected = _expected_wall_counts(view)
        population = [tile for tile, count in enumerate(expected) for _ in range(max(0, round(count * 10)))]
        if not population:
            return super().choose_discard(view)
        open_melds = len(view.own.melds)
        ranked: list[tuple[float, int]] = []
        for tile in legal:
            base = list(view.hand)
            base.remove(tile)
            total = 0.0
            for _ in range(self.samples):
                draw = self.random.choice(population)
                drawn = base + [draw]
                best = 20
                for discard in set(drawn):
                    candidate = drawn.copy()
                    candidate.remove(discard)
                    best = min(best, steps_to_ready(candidate, open_melds))
                total += -best
            ranked.append((total / self.samples, -tile))
        return -max(ranked)[1]

    def strategy_label(self) -> str:
        return "lookahead"


class BayesianSolverAgent(EfficiencyAgent):
    """Stateful self-seat agent that uses the live posterior and StrategyEngine."""

    def __init__(
        self,
        seed: int = 0,
        *,
        particles: int = 300,
        max_particles: int = 1200,
        rollouts: int = 12,
        horizon: int = 5,
        opponent_action_limit: int = 4,
        use_position_information: bool = True,
        position_mode: str = "none",
    ):
        super().__init__(seed=seed)
        self.particles = particles
        self.max_particles = max_particles
        self.rollouts = rollouts
        self.horizon = horizon
        self.opponent_action_limit = opponent_action_limit
        self.use_position_information = use_position_information
        self.position_mode = position_mode if use_position_information else "none"
        self.session: GameSession | None = None

    def start_game(
        self,
        *,
        seat: str,
        hand: tuple[int, ...],
        dealer: str,
        player_count: int,
    ) -> None:
        if seat != "self":
            raise ValueError("BayesianSolverAgent 当前只支持 self 观察座位")
        self.session = GameSession(
            list(hand),
            dealer,
            player_count=player_count,
            particles=self.particles,
            max_particles=self.max_particles,
            seed=self.random.randrange(1 << 30),
            position_mode=self.position_mode,
        )

    def observe_event(self, event: dict) -> None:
        if self.session is None:
            raise RuntimeError("Agent 尚未初始化对局")
        observed = dict(event)
        if not self.use_position_information:
            observed.pop("insert", None)
            observed.pop("slot", None)
        self.session.record(observed)

    def choose_discard(self, view: AgentView) -> int:
        if self.session is None:
            return super().choose_discard(view)
        engine = StrategyEngine(self.session.inference, seed=self.random.randrange(1 << 30))
        recommendations = engine.recommend_discards(
            self.session.state,
            rollout_count=self.rollouts,
            horizon=self.horizon,
            opponent_action_limit=self.opponent_action_limit,
        )
        return recommendations[0].tile

    def choose_response(
        self,
        view: AgentView,
        tile: int,
        source: str,
        legal_actions: tuple[str, ...],
    ) -> str:
        if "hu" in legal_actions:
            return "hu"
        return super().choose_response(view, tile, source, legal_actions)

    def choose_concealed_gang(self, view: AgentView, candidates: tuple[int, ...]) -> int | None:
        return super().choose_concealed_gang(view, candidates)

    def strategy_label(self) -> str:
        return "bayesian_solver"


class HybridSolverAgent(BayesianSolverAgent):
    """Efficiency baseline with paired Bayesian safe-policy improvements."""

    def __init__(
        self,
        seed: int = 0,
        *,
        particles: int = 300,
        max_particles: int = 1200,
        rollouts: int = 20,
        horizon: int = 4,
        opponent_action_limit: int = 4,
        confidence_z: float = 1.64,
        downside_weight: float = 0.25,
        use_position_information: bool = True,
        position_mode: str = "none",
    ):
        super().__init__(
            seed=seed,
            particles=particles,
            max_particles=max_particles,
            rollouts=rollouts,
            horizon=horizon,
            opponent_action_limit=opponent_action_limit,
            use_position_information=use_position_information,
            position_mode=position_mode,
        )
        self.confidence_z = confidence_z
        self.downside_weight = downside_weight
        self.decisions = 0
        self.overrides = 0

    def choose_discard(self, view: AgentView) -> int:
        if self.session is None:
            return EfficiencyAgent.choose_discard(self, view)
        recommendations = StrategyEngine(
            self.session.inference,
            seed=self.random.randrange(1 << 30),
        ).recommend_discards_hybrid(
            self.session.state,
            rollout_count=self.rollouts,
            horizon=self.horizon,
            opponent_action_limit=self.opponent_action_limit,
            confidence_z=self.confidence_z,
            downside_weight=self.downside_weight,
        )
        self.decisions += 1
        if any("覆盖牌效率基线" in reason for reason in recommendations[0].reasons):
            self.overrides += 1
        return recommendations[0].tile

    def strategy_label(self) -> str:
        return "hybrid_solver"
