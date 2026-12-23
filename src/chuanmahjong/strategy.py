"""Explainable discard search using exact hand math and hidden-state particles."""

from __future__ import annotations

import copy
import math
import random
from collections import Counter
from dataclasses import dataclass, field

from .hand import effective_tiles, hand_labels, is_win, steps_to_ready
from .inference import ParticleFilter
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
            completion, completion_se, mean_turn = self._offense_rollout(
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
            score = (
                -100.0 * ready_distance
                + 1.7 * sum(effective.values())
                + 35.0 * completion
                + fan_bonus
                - 120.0 * risk["any_win"]
                - 25.0 * risk["multi_ron"]
                - 12.0 * risk["call"]
            )

            reasons = [
                f"{_ready_distance_name(ready_distance)}",
                f"有效牌 {len(effective)} 种，预计牌墙中 {sum(effective.values()):.1f} 张",
                f"未来 {horizon} 次己方摸牌内成牌率约 {completion:.1%}（95% 采样误差约 ±{1.96 * completion_se:.1%}）",
                f"每条模拟最多显式生成 {opponent_action_limit} 次策略条件对手行动",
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
                    mean_win_turn=mean_turn,
                    risk=risk,
                    labels=labels,
                    reasons=reasons,
                )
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
    ) -> tuple[float, float, float | None]:
        if rollout_count <= 0:
            return 0.0, 0.0, None
        player = state.own
        wins: list[int] = []
        particles = self.particle_filter.particles if self.particle_filter else None
        weights = [particle.weight for particle in particles] if particles else None

        for rollout_index in range(rollout_count):
            rng = random.Random(rollout_seeds[rollout_index])
            hand = initial_hand.copy()
            sim_state = copy.deepcopy(state)
            sim_state.apply({"type": "discard", "player": "self", "tile": discarded_tile})
            opponent_actions = 0

            if particles:
                particle = rng.choices(particles, weights=weights, k=1)[0]
                wall = particle.wall.copy()
                opponent_hands = {
                    seat: concealed.copy()
                    for seat, concealed in particle.hands.items()
                }
                routes = {
                    seat: probabilities.copy()
                    for seat, probabilities in particle.strategies.items()
                }
            else:
                wall = []
                for tile, amount in enumerate(state.unknown_counts()):
                    wall.extend([tile] * amount)
                opponent_hands = {}
                routes = {}
            rng.shuffle(wall)
            won = False

            for turn in range(1, horizon + 1):
                for seat in sim_state.seats:
                    if seat == "self" or not sim_state.players[seat].active:
                        continue
                    if not wall:
                        break
                    if not particles or seat not in opponent_hands:
                        wall.pop()
                        continue

                    drawn = wall.pop()
                    opponent_hands[seat].append(drawn)
                    sim_state.apply({"type": "draw", "player": seat, "tile": None})
                    opponent_player = sim_state.players[seat]
                    route_prior = self.particle_filter.strategy_model.predict(
                        routes.get(seat),
                        opponent_hands[seat],
                        sim_state,
                        seat,
                    )
                    routes[seat] = route_prior

                    if is_win(
                        opponent_hands[seat],
                        opponent_player.open_meld_count,
                        opponent_player.dingque,
                    ):
                        route_values = self.particle_filter.strategy_model.route_values(
                            opponent_hands[seat], sim_state, seat
                        )
                        pass_likelihoods = self.particle_filter.strategy_model.pass_hu_likelihoods(
                            can_win=True,
                            future_value=max(route_values.values()),
                            route_values=route_values,
                        )
                        pass_probability = sum(
                            route_prior.get(mode, 0.0) * probability
                            for mode, probability in pass_likelihoods.items()
                        )
                        if rng.random() >= pass_probability:
                            sim_state.apply({"type": "hu", "player": seat})
                            continue

                    if opponent_actions < opponent_action_limit:
                        distribution = self.particle_filter.discard_distribution_for_hand(
                            opponent_hands[seat],
                            sim_state,
                            seat,
                            route_prior,
                        )
                        discarded = rng.choices(
                            list(distribution),
                            weights=list(distribution.values()),
                            k=1,
                        )[0]
                        _, route_posterior = self.particle_filter._discard_likelihood_and_routes(
                            opponent_hands[seat],
                            discarded,
                            sim_state,
                            seat,
                            route_prior,
                        )
                        routes[seat] = route_posterior
                        opponent_actions += 1
                    else:
                        discarded = self._legal_rollout_discard(
                            opponent_hands[seat],
                            opponent_player.dingque,
                            rng,
                        )
                    opponent_hands[seat].remove(discarded)
                    sim_state.apply({"type": "discard", "player": seat, "tile": discarded})
                    if sim_state.own.active and is_win(
                        hand + [discarded],
                        player.open_meld_count,
                        player.dingque,
                    ):
                        wins.append(turn)
                        won = True
                        break
                if won or not wall or not sim_state.own.active:
                    break

                drawn = wall.pop()
                hand.append(drawn)
                sim_state.apply({"type": "draw", "player": "self", "tile": drawn})
                if is_win(hand, player.open_meld_count, player.dingque):
                    wins.append(turn)
                    won = True
                    break
                discard = self._simulation_discard(
                    hand,
                    player.open_meld_count,
                    player.dingque,
                    wall,
                )
                hand.remove(discard)
                sim_state.apply({"type": "discard", "player": "self", "tile": discard})

        probability = len(wins) / rollout_count
        standard_error = math.sqrt(probability * (1 - probability) / rollout_count)
        mean_turn = sum(wins) / len(wins) if wins else None
        return probability, standard_error, mean_turn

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
