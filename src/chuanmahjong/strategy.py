"""Explainable discard search using exact hand math and hidden-state particles."""

from __future__ import annotations

import math
import random
from collections import Counter
from dataclasses import dataclass, field

from .hand import effective_tiles, hand_labels, is_win, steps_to_ready
from .inference import ParticleFilter
from .rollout import (
    AdaptiveRolloutAllocator,
    AdaptiveRolloutBudget,
    PosteriorRolloutEngine,
    RolloutConfig,
)
from .rules import GameState
from .tiles import format_tile, tile_suit


@dataclass
class Recommendation:
    tile: int
    score: float
    steps_to_ready: int
    effective: dict[int, float]
    completion_probability: float
    completion_standard_error: float
    expected_net_score: float
    net_score_standard_error: float
    worst_quintile_score: float
    mean_win_turn: float | None
    risk: dict
    labels: list[str] = field(default_factory=list)
    reasons: list[str] = field(default_factory=list)

    @property
    def effective_total(self) -> float:
        return sum(self.effective.values())


class StrategyEngine:
    def __init__(self, particle_filter: ParticleFilter | None = None, seed: int = 1):
        self.particle_filter = particle_filter
        self.random = random.Random(seed)

    def recommend_discards(
        self,
        state: GameState,
        *,
        rollout_count: int = 60,
        horizon: int = 8,
        opponent_action_limit: int = 6,
    ) -> list[Recommendation]:
        player = state.own
        if not player.active:
            raise ValueError("己方已经退出牌局")
        if player.hand is None:
            raise ValueError("缺少己方手牌")
        if is_win(player.hand, player.open_meld_count, player.dingque):
            raise ValueError("当前手牌已经胡牌，不应继续搜索弃牌")
        expected_before_discard = 14 - 3 * player.open_meld_count
        if len(player.hand) != expected_before_discard:
            raise ValueError(
                f"当前不是己方弃牌时点：暗牌应有 {expected_before_discard} 张，"
                f"实际为 {len(player.hand)} 张"
            )

        candidates = sorted(set(player.hand))
        if player.dingque:
            dingque_tiles = [tile for tile in candidates if tile_suit(tile) == player.dingque]
            if dingque_tiles:
                candidates = dingque_tiles

        wall_counts = (
            self.particle_filter.expected_wall_counts()
            if self.particle_filter
            else [max(0, 4 - count) for count in state.visible_counts()]
        )
        open_tiles = [meld.tile for meld in player.melds for _ in range(meld.size)]
        recommendations: list[Recommendation] = []
        rollout_seeds = [self.random.randrange(1 << 63) for _ in range(max(0, rollout_count))]

        for tile in candidates:
            after = player.hand.copy()
            after.remove(tile)
            ready_distance = steps_to_ready(after, player.open_meld_count)
            effective = effective_tiles(
                after,
                player.open_meld_count,
                wall_counts,
                dingque=player.dingque,
            )
            labels = hand_labels(after, open_tiles)
            risk = (
                self.particle_filter.discard_risk(tile, state)
                if self.particle_filter
                else {
                    "any_win": 0.0,
                    "expected_winners": 0.0,
                    "multi_ron": 0.0,
                    "call": 0.0,
                    "per_player": {},
                }
            )
            completion, completion_se, mean_turn, expected_net, net_score_se, worst_quintile = self._offense_rollout(
                after,
                state,
                discarded_tile=tile,
                rollout_count=rollout_count,
                horizon=horizon,
                opponent_action_limit=opponent_action_limit,
                rollout_seeds=rollout_seeds,
            )
            fan_bonus = 4.0 if "清一色方向" in labels else 0.0
            if "七对方向" in labels:
                fan_bonus += 2.0
            heuristic_score = (
                -100.0 * ready_distance
                + 1.7 * sum(effective.values())
                + fan_bonus
                - 120.0 * risk["any_win"]
                - 25.0 * risk["multi_ron"]
                - 12.0 * risk["call"]
            )
            if rollout_count > 0:
                score = (
                    20.0 * expected_net
                    + 5.0 * worst_quintile
                    + 10.0 * completion
                    - 5.0 * ready_distance
                    + 0.2 * sum(effective.values())
                )
            else:
                score = heuristic_score

            reasons = [
                f"{_ready_distance_name(ready_distance)}",
                f"有效牌 {len(effective)} 种，预计牌墙中 {sum(effective.values()):.1f} 张",
                f"未来 {horizon} 次己方摸牌内成牌率约 {completion:.1%}（95% 采样误差约 ±{1.96 * completion_se:.1%}）",
                f"每条模拟最多显式生成 {opponent_action_limit} 次策略条件对手行动",
                f"模拟预计净分 {expected_net:+.2f}（95% 约 ±{1.96 * net_score_se:.2f}），最差 20% 平均 {worst_quintile:+.2f}",
            ]
            if player.dingque and tile_suit(tile) == player.dingque:
                left = sum(1 for value in after if tile_suit(value) == player.dingque)
                reasons.insert(0, f"属于缺门，打后还剩 {left} 张缺门牌")
            if self.particle_filter:
                reasons.append(
                    f"估计点炮 {risk['any_win']:.1%}，一炮多响 {risk['multi_ron']:.1%}，被碰杠 {risk['call']:.1%}"
                )

            recommendations.append(
                Recommendation(
                    tile=tile,
                    score=score,
                    steps_to_ready=ready_distance,
                    effective=effective,
                    completion_probability=completion,
                    completion_standard_error=completion_se,
                    expected_net_score=expected_net,
                    net_score_standard_error=net_score_se,
                    worst_quintile_score=worst_quintile,
                    mean_win_turn=mean_turn,
                    risk=risk,
                    labels=labels,
                    reasons=reasons,
                )
            )

        if rollout_count > 0 and recommendations:
            efficiency_choice = min(
                recommendations,
                key=lambda item: (
                    item.steps_to_ready,
                    -item.effective_total,
                    item.tile,
                ),
            )
            model_choice = max(recommendations, key=lambda item: item.score)
            if model_choice.tile != efficiency_choice.tile:
                difference = model_choice.expected_net_score - efficiency_choice.expected_net_score
                difference_se = math.sqrt(
                    model_choice.net_score_standard_error ** 2
                    + efficiency_choice.net_score_standard_error ** 2
                )
                if not math.isfinite(difference_se) or difference <= 1.96 * difference_se:
                    efficiency_choice.score = max(item.score for item in recommendations) + 1e-6
                    efficiency_choice.reasons.append(
                        "模拟净分优势未超过 95% 不确定区间，采用牌效率基线保护"
                    )
        recommendations.sort(key=lambda item: item.score, reverse=True)
        return recommendations

    @staticmethod
    def _public_efficiency_choice(
        state: GameState,
        recommendations: list[Recommendation],
    ) -> Recommendation:
        own_counts = Counter(state.own.hand)
        remaining = [
            max(0, 4 - state.revealed_counts[tile] - own_counts[tile])
            for tile in range(27)
        ]
        unseen = sum(remaining)
        availability = [
            count * state.wall_remaining / unseen if unseen else 0.0
            for count in remaining
        ]
        ranked = []
        for item in recommendations:
            reduced = state.own.hand.copy()
            reduced.remove(item.tile)
            distance = steps_to_ready(reduced, state.own.open_meld_count)
            useful = effective_tiles(
                reduced,
                state.own.open_meld_count,
                availability,
                dingque=state.own.dingque,
            )
            score = -100.0 * distance + 2.0 * sum(useful.values())
            ranked.append((round(score, 9), -item.tile, item))
        return max(ranked)[2]

    def recommend_discards_hybrid(
        self,
        state: GameState,
        *,
        rollout_count: int = 30,
        horizon: int = 5,
        opponent_action_limit: int = 4,
        confidence_z: float = 1.64,
        downside_weight: float = 0.25,
        max_candidates: int = 4,
    ) -> list[Recommendation]:
        """Safe policy improvement over the deterministic efficiency baseline."""
        recommendations = self.recommend_discards(
            state,
            rollout_count=0,
            horizon=horizon,
            opponent_action_limit=opponent_action_limit,
        )
        if self.particle_filter is None or rollout_count <= 0:
            return recommendations
        baseline = self._public_efficiency_choice(state, recommendations)
        tested = recommendations[: max(1, max_candidates)]
        if baseline not in tested:
            tested.append(baseline)
        tested_tiles = {item.tile for item in tested}
        for item in recommendations:
            if item.tile not in tested_tiles:
                item.score = float("-inf")
                item.reasons.append("未进入混合策略候选集，沿用牌效率预筛选结果")
        particles = self.particle_filter.particles
        weights = [particle.weight for particle in particles]
        engine = PosteriorRolloutEngine(self.particle_filter)
        seeds = [self.random.randrange(1 << 63) for _ in range(rollout_count)]
        outcomes: dict[int, list] = {}
        for item in tested:
            hand = state.own.hand.copy()
            hand.remove(item.tile)
            action_outcomes = []
            for rollout_seed in seeds:
                rng = random.Random(rollout_seed)
                particle = rng.choices(particles, weights=weights, k=1)[0]
                action_outcomes.append(
                    engine.simulate_candidate(
                        state,
                        hand,
                        item.tile,
                        particle,
                        seed=rollout_seed,
                        config=RolloutConfig(
                            horizon=horizon,
                            opponent_action_limit=opponent_action_limit,
                        ),
                    )
                )
            outcomes[item.tile] = action_outcomes

        def utility(outcome) -> float:
            downside = min(0.0, float(outcome.net_score))
            return float(outcome.net_score) + downside_weight * downside

        baseline_utilities = [utility(outcome) for outcome in outcomes[baseline.tile]]
        selected = baseline
        selected_lcb = 0.0
        for item in tested:
            action_outcomes = outcomes[item.tile]
            scores = [outcome.net_score for outcome in action_outcomes]
            wins = [outcome.win_turn for outcome in action_outcomes if outcome.won and outcome.win_turn]
            probability = len(wins) / rollout_count
            item.completion_probability = probability
            item.completion_standard_error = math.sqrt(
                probability * (1 - probability) / rollout_count
            )
            item.expected_net_score = sum(scores) / rollout_count
            if rollout_count > 1:
                variance = sum(
                    (score - item.expected_net_score) ** 2 for score in scores
                ) / (rollout_count - 1)
                item.net_score_standard_error = math.sqrt(variance / rollout_count)
            else:
                item.net_score_standard_error = float("inf")
            tail_count = max(1, math.ceil(rollout_count * 0.20))
            item.worst_quintile_score = sum(sorted(scores)[:tail_count]) / tail_count
            item.mean_win_turn = sum(wins) / len(wins) if wins else None

            differences = [
                utility(outcome) - baseline_utility
                for outcome, baseline_utility in zip(action_outcomes, baseline_utilities)
            ]
            mean_difference = sum(differences) / rollout_count
            if rollout_count > 1:
                difference_variance = sum(
                    (difference - mean_difference) ** 2 for difference in differences
                ) / (rollout_count - 1)
                difference_se = math.sqrt(difference_variance / rollout_count)
            else:
                difference_se = float("inf")
            lower_bound = mean_difference - confidence_z * difference_se
            item.score = lower_bound
            item.reasons.append(
                f"相对牌效率基线的风险调整净分差 {mean_difference:+.2f}，"
                f"单侧置信下界 {lower_bound:+.2f}"
            )
            if item.tile != baseline.tile and lower_bound > selected_lcb:
                selected = item
                selected_lcb = lower_bound

        if selected.tile == baseline.tile:
            baseline.reasons.append("没有 Bayesian 候选通过安全改进门槛，保持牌效率行动")
        else:
            selected.reasons.append("Bayesian 候选通过安全改进门槛，覆盖牌效率基线")
        selected.score = max(item.score for item in tested) + 1e-6
        recommendations.sort(key=lambda item: item.score, reverse=True)
        return recommendations

    def recommend_discards_adaptive(
        self,
        state: GameState,
        *,
        budget: AdaptiveRolloutBudget | None = None,
        horizon: int = 8,
        opponent_action_limit: int = 6,
    ) -> list[Recommendation]:
        if self.particle_filter is None:
            return self.recommend_discards(state, rollout_count=0, horizon=horizon)
        budget = budget or AdaptiveRolloutBudget()
        recommendations = self.recommend_discards(
            state,
            rollout_count=0,
            horizon=horizon,
            opponent_action_limit=opponent_action_limit,
        )
        by_tile = {item.tile: item for item in recommendations}
        rollout_engine = PosteriorRolloutEngine(self.particle_filter)
        particles = self.particle_filter.particles
        weights = [particle.weight for particle in particles]

        def simulate(action: int, rollout_seed: int):
            rng = random.Random(rollout_seed)
            particle = rng.choices(particles, weights=weights, k=1)[0]
            hand = state.own.hand.copy()
            hand.remove(action)
            return rollout_engine.simulate_candidate(
                state,
                hand,
                action,
                particle,
                seed=rollout_seed,
                config=RolloutConfig(
                    horizon=horizon,
                    opponent_action_limit=opponent_action_limit,
                ),
            )

        allocator = AdaptiveRolloutAllocator(
            budget,
            seed=self.random.randrange(1 << 30),
        )
        stats = allocator.evaluate(list(by_tile), simulate)
        for tile, item in by_tile.items():
            result = stats[tile]
            probability = result.win_probability
            probability_se = math.sqrt(
                probability * (1 - probability) / result.samples
            )
            scores = [outcome.net_score for outcome in result.outcomes]
            tail_count = max(1, math.ceil(len(scores) * 0.20))
            worst = sum(sorted(scores)[:tail_count]) / tail_count
            wins = [
                outcome.win_turn
                for outcome in result.outcomes
                if outcome.won and outcome.win_turn is not None
            ]
            item.score = (
                20.0 * result.mean_score
                + 5.0 * worst
                + 10.0 * probability
                - 5.0 * item.steps_to_ready
                + 0.2 * item.effective_total
            )
            item.completion_probability = probability
            item.completion_standard_error = probability_se
            item.expected_net_score = result.mean_score
            item.net_score_standard_error = result.score_standard_error
            item.worst_quintile_score = worst
            item.mean_win_turn = sum(wins) / len(wins) if wins else None
            item.reasons.append(
                f"自适应模拟 {result.samples} 次，净分 95% CI "
                f"[{result.confidence_interval()[0]:+.2f}, {result.confidence_interval()[1]:+.2f}]"
            )
        recommendations.sort(key=lambda item: item.score, reverse=True)
        return recommendations

    def _offense_rollout(
        self,
        initial_hand: list[int],
        state: GameState,
        *,
        discarded_tile: int,
        rollout_count: int,
        horizon: int,
        opponent_action_limit: int,
        rollout_seeds: list[int],
    ) -> tuple[float, float, float | None, float, float, float]:
        if rollout_count <= 0 or self.particle_filter is None:
            return 0.0, 0.0, None, 0.0, 0.0, 0.0
        particles = self.particle_filter.particles
        weights = [particle.weight for particle in particles]
        rollout_engine = PosteriorRolloutEngine(self.particle_filter)
        outcomes = []
        for rollout_index in range(rollout_count):
            rng = random.Random(rollout_seeds[rollout_index])
            particle = rng.choices(particles, weights=weights, k=1)[0]
            outcomes.append(
                rollout_engine.simulate_candidate(
                    state,
                    initial_hand,
                    discarded_tile,
                    particle,
                    seed=rollout_seeds[rollout_index],
                    config=RolloutConfig(
                        horizon=horizon,
                        opponent_action_limit=opponent_action_limit,
                    ),
                )
            )
        wins = [outcome.win_turn for outcome in outcomes if outcome.won and outcome.win_turn is not None]
        probability = len(wins) / rollout_count
        standard_error = math.sqrt(probability * (1 - probability) / rollout_count)
        mean_turn = sum(wins) / len(wins) if wins else None
        scores = [outcome.net_score for outcome in outcomes]
        expected_net = sum(scores) / len(scores)
        if len(scores) > 1:
            score_variance = sum((score - expected_net) ** 2 for score in scores) / (len(scores) - 1)
            net_score_se = math.sqrt(score_variance / len(scores))
        else:
            net_score_se = float("inf")
        tail_count = max(1, math.ceil(len(scores) * 0.20))
        worst_quintile = sum(sorted(scores)[:tail_count]) / tail_count
        return probability, standard_error, mean_turn, expected_net, net_score_se, worst_quintile

    @staticmethod
    def _legal_rollout_discard(
        hand: list[int],
        dingque: str | None,
        rng: random.Random,
    ) -> int:
        legal = sorted(set(hand))
        if dingque:
            forced = [tile for tile in legal if tile_suit(tile) == dingque]
            if forced:
                legal = forced
        return rng.choice(legal)

    @staticmethod
    def _simulation_discard(hand: list[int], open_melds: int, dingque: str | None, wall: list[int]) -> int:
        candidates = sorted(set(hand))
        if dingque:
            forced = [tile for tile in candidates if tile_suit(tile) == dingque]
            if forced:
                candidates = forced
        wall_counts = Counter(wall)
        ranked: list[tuple[int, float, int]] = []
        for tile in candidates:
            reduced = hand.copy()
            reduced.remove(tile)
            ready_distance = steps_to_ready(reduced, open_melds)
            useful = effective_tiles(
                reduced,
                open_melds,
                [wall_counts[index] for index in range(27)],
                dingque=dingque,
            )
            ranked.append((ready_distance, -sum(useful.values()), tile))
        return min(ranked)[2]


def _ready_distance_name(value: int) -> str:
    if value == -1:
        return "弃牌后已经构成胡牌（通常不应继续弃牌）"
    if value == 0:
        return "弃牌后只差一张合适的牌即可胡"
    return f"弃牌后还需至少 {value} 次有效改善，才能进入只差一张牌即可胡的状态"


def format_recommendations(items: list[Recommendation], limit: int = 5) -> str:
    lines: list[str] = []
    for index, item in enumerate(items[:limit], 1):
        lines.append(f"{index}. 打 {format_tile(item.tile)}  综合分 {item.score:.1f}")
        for reason in item.reasons:
            lines.append(f"   - {reason}")
        if item.effective:
            values = ", ".join(
                f"{format_tile(tile)}≈{amount:.1f}张" for tile, amount in item.effective.items()
            )
            lines.append(f"   - 有效牌：{values}")
        if item.labels:
            lines.append(f"   - 方向：{'、'.join(item.labels)}")
    return "\n".join(lines)
