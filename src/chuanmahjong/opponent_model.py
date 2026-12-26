"""Rao-Blackwellized latent strategy model for opponent actions."""

from __future__ import annotations

import math
from dataclasses import dataclass

from .rules import GameState
from .tiles import tile_suit, to_counts

STRATEGY_MODES = (
    "flexible",
    "fast",
    "pure_m",
    "pure_p",
    "pure_s",
    "seven_pairs",
    "all_pongs",
    "defense",
)


@dataclass(frozen=True)
class DiscardFeatures:
    tile: int
    hand_after: tuple[int, ...]
    steps: int
    progress_probability: float
    expected_live_wall_copies: float
    discardability: float


class StrategyPosteriorModel:
    def __init__(
        self,
        *,
        persistence: float = 0.82,
        mode_temperature: float = 1.5,
        action_temperature: float = 1.0,
        random_action: float = 0.30,
        clear_timing_weight: float = 0.0,
    ):
        self.persistence = persistence
        self.mode_temperature = mode_temperature
        self.action_temperature = action_temperature
        self.random_action = random_action
        self.clear_timing_weight = clear_timing_weight

    def initial(self, hand: list[int], state: GameState, seat: str) -> dict[str, float]:
        return self._softmax(self.route_values(hand, state, seat), self.mode_temperature)

    def route_values(self, hand: list[int], state: GameState, seat: str) -> dict[str, float]:
        return self._mode_values(hand, state, seat)

    def predict(
        self,
        previous: dict[str, float] | None,
        hand: list[int],
        state: GameState,
        seat: str,
    ) -> dict[str, float]:
        hand_prior = self.initial(hand, state, seat)
        if not previous:
            return hand_prior
        predicted = {
            mode: self.persistence * previous.get(mode, 0.0)
            + (1 - self.persistence) * hand_prior[mode]
            for mode in STRATEGY_MODES
        }
        return self._normalize(predicted)

    def discard_action_probabilities(
        self,
        features: dict[int, DiscardFeatures],
        state: GameState,
        seat: str,
    ) -> dict[str, dict[int, float]]:
        result: dict[str, dict[int, float]] = {}
        for mode in STRATEGY_MODES:
            utilities = {
                tile: self._discard_utility(mode, feature, state, seat)
                for tile, feature in features.items()
            }
            strategic = self._softmax(utilities, self.action_temperature)
            random_probability = 1.0 / len(features)
            result[mode] = {
                tile: (1 - self.random_action) * strategic[tile]
                + self.random_action * random_probability
                for tile in features
            }
        return result

    def update_from_action(
        self,
        prior: dict[str, float],
        likelihoods: dict[str, float],
    ) -> tuple[float, dict[str, float]]:
        joint = {
            mode: prior.get(mode, 0.0) * max(1e-12, likelihoods.get(mode, 0.0))
            for mode in STRATEGY_MODES
        }
        marginal = sum(joint.values())
        if marginal <= 0:
            return 1e-12, self._normalize(prior)
        return marginal, {mode: value / marginal for mode, value in joint.items()}

    def call_likelihoods(self, *, tile: int, call: str) -> dict[str, float]:
        likelihoods: dict[str, float] = {}
        for mode in STRATEGY_MODES:
            value = 0.25
            if mode == "seven_pairs":
                value = 1e-6
            elif mode == "all_pongs":
                value = 0.95
            elif mode.startswith("pure_"):
                value = 0.90 if tile_suit(tile) == mode[-1] else 1e-5
            elif mode == "fast":
                value = 0.65
            elif mode == "flexible":
                value = 0.50
            if call == "gang" and mode == "all_pongs":
                value = 0.98
            likelihoods[mode] = value
        return likelihoods

    def condition_on_call(
        self,
        prior: dict[str, float],
        *,
        tile: int,
        call: str,
    ) -> dict[str, float]:
        return self.update_from_action(
            prior,
            self.call_likelihoods(tile=tile, call=call),
        )[1]

    def position_route_likelihoods(
        self,
        *,
        event_type: str,
        tile: int,
        row: list[int],
        slot: int | None = None,
    ) -> dict[str, float]:
        likelihoods = {mode: 1.0 for mode in STRATEGY_MODES}
        suit = tile_suit(tile)
        suit_counts = {candidate: sum(tile_suit(value) == candidate for value in row) for candidate in "mps"}
        dominant = max(suit_counts, key=suit_counts.get) if row else suit
        for mode in ("pure_m", "pure_p", "pure_s"):
            target = mode[-1]
            if event_type == "discard":
                likelihoods[mode] = 1.12 if suit != target else 0.62
            elif event_type == "draw":
                if suit == target and dominant == target:
                    likelihoods[mode] = 1.12
                elif suit != target and dominant == target:
                    likelihoods[mode] = 0.88
                else:
                    likelihoods[mode] = 0.97
        if event_type == "discard":
            likelihoods["fast"] = 1.05
            likelihoods["flexible"] = 1.02
        return likelihoods

    def pass_hu_likelihoods(
        self,
        *,
        can_win: bool,
        future_value: float,
        route_values: dict[str, float] | None = None,
    ) -> dict[str, float]:
        if not can_win:
            return {mode: 0.995 for mode in STRATEGY_MODES}
        values = {
            "flexible": 0.10,
            "fast": 0.03,
            "pure_m": 0.08 + 0.42 * future_value,
            "pure_p": 0.08 + 0.42 * future_value,
            "pure_s": 0.08 + 0.42 * future_value,
            "seven_pairs": 0.10 + 0.45 * future_value,
            "all_pongs": 0.08 + 0.38 * future_value,
            "defense": 0.06,
        }
        if route_values:
            finite = [value for value in route_values.values() if value > -50]
            low = min(finite) if finite else 0.0
            high = max(finite) if finite else 1.0
            scale = max(1e-9, high - low)
            for mode in ("pure_m", "pure_p", "pure_s", "seven_pairs", "all_pongs"):
                viability = max(0.0, min(1.0, (route_values.get(mode, low) - low) / scale))
                values[mode] *= 0.35 + 0.65 * viability
        return {mode: min(0.75, max(0.02, value)) for mode, value in values.items()}

    def blend_after_hand_mutation(
        self,
        previous: dict[str, float],
        hand: list[int],
        state: GameState,
        seat: str,
        *,
        retained_history: float = 0.50,
    ) -> dict[str, float]:
        current = self.initial(hand, state, seat)
        return self._normalize(
            {
                mode: retained_history * previous.get(mode, 0.0)
                + (1 - retained_history) * current[mode]
                for mode in STRATEGY_MODES
            }
        )

    def _mode_values(self, hand: list[int], state: GameState, seat: str) -> dict[str, float]:
        player = state.players[seat]
        counts = to_counts(hand)
        total = max(1, len(hand))
        suit_counts = {
            suit: sum(tile_suit(tile) == suit for tile in hand)
            for suit in "mps"
        }
        pairs = sum(count // 2 for count in counts)
        triplets = sum(count // 3 for count in counts)
        open_melds = player.open_meld_count
        values = {
            "flexible": 1.5,
            "fast": 1.0 + open_melds,
            "pure_m": 5.0 * suit_counts["m"] / total - 2.5 * (total - suit_counts["m"]) / total,
            "pure_p": 5.0 * suit_counts["p"] / total - 2.5 * (total - suit_counts["p"]) / total,
            "pure_s": 5.0 * suit_counts["s"] / total - 2.5 * (total - suit_counts["s"]) / total,
            "seven_pairs": 1.2 * pairs if open_melds == 0 else -100.0,
            "all_pongs": 1.4 * (triplets + open_melds) + 0.55 * pairs,
            "defense": 0.35 + 0.20 * open_melds,
        }
        if player.cleared_dingque_event is not None:
            early_clear = max(
                0.0,
                1.0 - player.cleared_dingque_event / max(12.0, state.player_count * 8.0),
            )
            values["fast"] += self.clear_timing_weight * early_clear
            values["flexible"] += 0.25 * early_clear
        public_by_suit = {
            suit: sum(
                state.revealed_counts[tile]
                for tile in range(27)
                if tile_suit(tile) == suit
            )
            for suit in "mps"
        }
        for mode in ("pure_m", "pure_p", "pure_s"):
            target = mode[-1]
            # Publicly exhausted target-suit tiles reduce route viability and
            # eventually move probability back toward fast/flexible play.
            values[mode] -= 0.12 * public_by_suit[target]
            exposed_suits = {
                tile_suit(meld.tile)
                for meld in player.melds
            }
            if exposed_suits and exposed_suits != {target}:
                values[mode] = -100.0
        return values

    def _discard_utility(
        self,
        mode: str,
        feature: DiscardFeatures,
        state: GameState,
        seat: str,
    ) -> float:
        log_progress = math.log(max(feature.progress_probability, 1e-8))
        speed = (
            -1.35 * max(0, feature.steps)
            + 0.95 * log_progress
            + 0.08 * math.log1p(feature.expected_live_wall_copies)
        )
        hand = list(feature.hand_after)
        counts = to_counts(hand)
        open_melds = state.players[seat].open_meld_count
        if mode == "fast":
            return speed + 0.08 * feature.discardability
        if mode == "flexible":
            return speed + 0.04 * feature.discardability
        if mode.startswith("pure_"):
            suit = mode[-1]
            target = sum(tile_suit(tile) == suit for tile in hand)
            off_suit = len(hand) - target
            return 0.35 * speed + 0.42 * target - 0.65 * off_suit
        if mode == "seven_pairs":
            if open_melds:
                return -100.0
            pairs = sum(count // 2 for count in counts)
            roots = sum(count // 4 for count in counts)
            return 0.30 * speed + 1.15 * pairs + 0.35 * roots
        if mode == "all_pongs":
            triplets = sum(count // 3 for count in counts)
            pairs = sum(1 for count in counts if count >= 2)
            return 0.32 * speed + 1.25 * (triplets + open_melds) + 0.50 * pairs
        if mode == "defense":
            visible = state.revealed_counts[feature.tile]
            return 0.20 * speed + 0.80 * visible + 0.35 * feature.discardability
        raise ValueError(f"未知策略模式：{mode}")

    @staticmethod
    def _softmax(values: dict, temperature: float) -> dict:
        peak = max(values.values())
        weights = {
            key: math.exp(max(-60.0, min(60.0, (value - peak) / temperature)))
            for key, value in values.items()
        }
        return StrategyPosteriorModel._normalize(weights)

    @staticmethod
    def _normalize(values: dict) -> dict:
        total = sum(values.values())
        if total <= 0:
            uniform = 1.0 / len(values)
            return {key: uniform for key in values}
        return {key: value / total for key, value in values.items()}
