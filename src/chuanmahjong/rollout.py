"""Route-conditioned posterior rollout engine for candidate decisions."""

from __future__ import annotations

import copy
import random
from collections import Counter
from dataclasses import dataclass

from .hand import effective_tiles, is_win, steps_to_ready
from .inference import Particle, ParticleFilter
from .rules import GameState
from .settlement import SettlementEngine
from .tiles import tile_suit


@dataclass(frozen=True)
class RolloutConfig:
    horizon: int = 8
    opponent_action_limit: int = 6


@dataclass(frozen=True)
class RolloutOutcome:
    won: bool
    win_turn: int | None
    net_score: int
    opponent_actions: int
    deal_ins: int


class PosteriorRolloutEngine:
    def __init__(
        self,
        particle_filter: ParticleFilter,
        settlement: SettlementEngine | None = None,
    ):
        self.particle_filter = particle_filter
        self.settlement = settlement or SettlementEngine()

    def simulate_candidate(
        self,
        state: GameState,
        initial_hand: list[int],
        discarded_tile: int,
        particle: Particle,
        *,
        seed: int,
        config: RolloutConfig,
    ) -> RolloutOutcome:
        rng = random.Random(seed)
        sim_state = copy.deepcopy(state)
        hand = initial_hand.copy()
        opponent_hands = {
            seat: concealed.copy()
            for seat, concealed in particle.hands.items()
        }
        routes = {
            seat: probabilities.copy()
            for seat, probabilities in particle.strategies.items()
        }
        wall = particle.wall.copy()
        rng.shuffle(wall)
        scores = Counter({seat: 0 for seat in sim_state.players})
        deal_ins = 0
        opponent_actions = 0

        sim_state.apply({"type": "discard", "player": "self", "tile": discarded_tile})
        deal_ins += self._resolve_opponent_wins(
            sim_state,
            opponent_hands,
            routes,
            discarded_tile,
            source="self",
            scores=scores,
            rng=rng,
        )

        for turn in range(1, config.horizon + 1):
            if not sim_state.own.active or not wall:
                break
            for seat in sim_state.seats:
                if seat == "self" or not sim_state.players[seat].active:
                    continue
                if not wall:
                    break
                drawn = wall.pop()
                opponent_hands[seat].append(drawn)
                sim_state.apply({"type": "draw", "player": seat, "tile": None})
                player = sim_state.players[seat]
                route_prior = self.particle_filter.strategy_model.predict(
                    routes.get(seat),
                    opponent_hands[seat],
                    sim_state,
                    seat,
                )
                routes[seat] = route_prior

                if is_win(opponent_hands[seat], player.open_meld_count, player.dingque):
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
                        settlement = self.settlement.settle_win(
                            sim_state,
                            seat,
                            opponent_hands[seat],
                            source=None,
                        )
                        self.settlement.apply_deltas(scores, settlement.deltas)
                        sim_state.apply({"type": "hu", "player": seat})
                        continue

                if opponent_actions < config.opponent_action_limit:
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
                    _, routes[seat] = self.particle_filter._discard_likelihood_and_routes(
                        opponent_hands[seat],
                        discarded,
                        sim_state,
                        seat,
                        route_prior,
                    )
                    opponent_actions += 1
                else:
                    discarded = self._legal_random_discard(
                        opponent_hands[seat],
                        player.dingque,
                        rng,
                    )
                opponent_hands[seat].remove(discarded)
                sim_state.apply({"type": "discard", "player": seat, "tile": discarded})
                if sim_state.own.active and is_win(
                    hand + [discarded],
                    sim_state.own.open_meld_count,
                    sim_state.own.dingque,
                ):
                    settlement = self.settlement.settle_win(
                        sim_state,
                        "self",
                        hand,
                        source=seat,
                        winning_tile=discarded,
                    )
                    self.settlement.apply_deltas(scores, settlement.deltas)
                    return RolloutOutcome(True, turn, scores["self"], opponent_actions, deal_ins)

            if not sim_state.own.active or not wall:
                break
            drawn = wall.pop()
            hand.append(drawn)
            sim_state.apply({"type": "draw", "player": "self", "tile": drawn})
            if is_win(hand, sim_state.own.open_meld_count, sim_state.own.dingque):
                settlement = self.settlement.settle_win(
                    sim_state,
                    "self",
                    hand,
                    source=None,
                )
                self.settlement.apply_deltas(scores, settlement.deltas)
                return RolloutOutcome(True, turn, scores["self"], opponent_actions, deal_ins)
            discarded = self._efficient_discard(
                hand,
                sim_state.own.open_meld_count,
                sim_state.own.dingque,
                wall,
            )
            hand.remove(discarded)
            sim_state.apply({"type": "discard", "player": "self", "tile": discarded})
            deal_ins += self._resolve_opponent_wins(
                sim_state,
                opponent_hands,
                routes,
                discarded,
                source="self",
                scores=scores,
                rng=rng,
            )

        return RolloutOutcome(False, None, scores["self"], opponent_actions, deal_ins)

    def _resolve_opponent_wins(
        self,
        state: GameState,
        hands: dict[str, list[int]],
        routes: dict[str, dict[str, float]],
        tile: int,
        *,
        source: str,
        scores: Counter[str],
        rng: random.Random,
    ) -> int:
        winners: list[str] = []
        for seat, hand in hands.items():
            player = state.players[seat]
            if not player.active or not is_win(
                hand + [tile], player.open_meld_count, player.dingque
            ):
                continue
            route_prior = self.particle_filter.strategy_model.predict(
                routes.get(seat), hand, state, seat
            )
            route_values = self.particle_filter.strategy_model.route_values(hand, state, seat)
            passes = self.particle_filter.strategy_model.pass_hu_likelihoods(
                can_win=True,
                future_value=max(route_values.values()),
                route_values=route_values,
            )
            pass_probability = sum(
                route_prior.get(mode, 0.0) * probability
                for mode, probability in passes.items()
            )
            if rng.random() >= pass_probability:
                winners.append(seat)
        for winner in winners:
            settlement = self.settlement.settle_win(
                state,
                winner,
                hands[winner],
                source=source,
                winning_tile=tile,
            )
            self.settlement.apply_deltas(scores, settlement.deltas)
            state.apply({"type": "hu", "player": winner, "tile": tile})
        return len(winners)

    @staticmethod
    def _legal_random_discard(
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
    def _efficient_discard(
        hand: list[int],
        open_melds: int,
        dingque: str | None,
        wall: list[int],
    ) -> int:
        legal = sorted(set(hand))
        if dingque:
            forced = [tile for tile in legal if tile_suit(tile) == dingque]
            if forced:
                legal = forced
        wall_counts = Counter(wall)
        ranked = []
        for tile in legal:
            reduced = hand.copy()
            reduced.remove(tile)
            distance = steps_to_ready(reduced, open_melds)
            useful = effective_tiles(
                reduced,
                open_melds,
                [wall_counts[index] for index in range(27)],
                dingque=dingque,
            )
            ranked.append((distance, -sum(useful.values()), tile))
        return min(ranked)[2]
