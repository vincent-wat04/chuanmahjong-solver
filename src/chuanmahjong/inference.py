"""Sequential Monte Carlo model for opponents' concealed tiles."""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Any

from .hand import is_win, steps_to_ready
from .layout_model import (
    LAYOUT_HYPOTHESES,
    LayoutPosteriorModel,
    PositionMode,
)
from .opponent_model import (
    STRATEGY_MODES,
    DiscardFeatures,
    StrategyPosteriorModel,
)
from .rules import GameState
from .stage import RoundStage, StagePriorModel, assess_stage
from .templates import (
    feasible_winning_templates,
    sample_conditional_template,
    template_prior_probability,
)
from .tiles import from_counts, tile_rank, tile_suit, to_counts


@lru_cache(maxsize=400_000)
def _one_draw_progress(
    hand_counts: tuple[int, ...],
    remaining_counts: tuple[int, ...],
    unseen_slots: int,
    wall_slots: int,
    open_melds: int,
    dingque: str | None,
) -> tuple[int, float, float, tuple[int, ...]]:
    """Evaluate exact one-draw improvements from the acting player's view."""
    current_steps = steps_to_ready(hand_counts, open_melds, counts_input=True)
    improving: list[int] = []
    improved_copies = 0
    work = list(hand_counts)
    for tile, remaining in enumerate(remaining_counts):
        if remaining <= 0 or work[tile] >= 4:
            continue
        if dingque and tile_suit(tile) == dingque:
            continue
        work[tile] += 1
        next_steps = steps_to_ready(work, open_melds, counts_input=True)
        work[tile] -= 1
        if next_steps < current_steps:
            improving.append(tile)
            improved_copies += remaining

    if unseen_slots <= 0:
        return current_steps, 0.0, 0.0, tuple(improving)
    probability = improved_copies / unseen_slots
    expected_wall_copies = improved_copies * wall_slots / unseen_slots
    return current_steps, probability, expected_wall_copies, tuple(improving)


class InferenceDegenerated(RuntimeError):
    """All particles contradicted an observation."""


@dataclass
class Particle:
    hands: dict[str, list[int]]
    wall: list[int]
    weight: float = 1.0
    strategies: dict[str, dict[str, float]] = field(default_factory=dict)
    layouts: dict[str, dict[str, float]] = field(default_factory=dict)
    recent_draws: dict[str, tuple[int, int | None, int, int]] = field(default_factory=dict)
    rows: dict[str, list[int]] = field(default_factory=dict)
    layout_styles: dict[str, str] = field(default_factory=dict)
    position_history: dict[str, list[dict[str, Any]]] = field(default_factory=dict)

    def clone(self) -> "Particle":
        return Particle(
            hands={seat: hand.copy() for seat, hand in self.hands.items()},
            wall=self.wall.copy(),
            weight=self.weight,
            strategies={seat: probabilities.copy() for seat, probabilities in self.strategies.items()},
            layouts={seat: probabilities.copy() for seat, probabilities in self.layouts.items()},
            recent_draws=self.recent_draws.copy(),
            rows={seat: row.copy() for seat, row in self.rows.items()},
            layout_styles=self.layout_styles.copy(),
            position_history={
                seat: [event.copy() for event in events]
                for seat, events in self.position_history.items()
            },
        )

    def signature(self) -> tuple[tuple[int, ...], ...]:
        # The wall is implied by opponent hands and known tile totals.
        hand_signature = tuple(
            tuple(sorted(self.hands[seat]))
            for seat in sorted(self.hands)
        )
        row_signature = tuple(
            tuple(self.rows.get(seat, ()))
            for seat in sorted(self.hands)
        )
        return hand_signature + row_signature


@dataclass(frozen=True)
class ParticleHistoryFrame:
    event: str
    particles: tuple[Particle, ...]
    ancestors: tuple[int, ...]


@dataclass
class InferenceDiagnostics:
    event: str = "init"
    particle_count: int = 0
    posterior_ess: float = 0.0
    survival_ratio: float = 1.0
    unique_before: int = 0
    unique_after: int = 0
    resampled: bool = False
    target_count: int = 0
    observation_hits: int | None = None


class ParticleFilter:
    """Approximate hidden hands while respecting all known tile counts."""

    def __init__(
        self,
        state: GameState,
        size: int = 1500,
        seed: int = 0,
        max_size: int | None = None,
        record_history: bool = False,
        position_mode: PositionMode | str = PositionMode.NONE,
        use_absence_evidence: bool = False,
    ):
        if size < 100:
            raise ValueError("粒子数量至少为 100")
        self.base_size = size
        self.max_size = max(size, max_size or min(12_000, size * 4))
        self.size = size
        self.random = random.Random(seed)
        self.strategy_model = StrategyPosteriorModel()
        self.position_mode = PositionMode(position_mode)
        self.use_absence_evidence = use_absence_evidence
        self.layout_model = LayoutPosteriorModel(mode=self.position_mode)
        self.stage_model = StagePriorModel()
        self.current_stage = assess_stage(state).stage
        self.particles: list[Particle] = []
        self.opponents = tuple(seat for seat in state.seats if seat != "self")
        self.stable_events = 0
        self._observation_hits: int | None = None
        self.inference_event_index = 0
        self.temporal_draw_probabilities: dict[str, float] = {}
        self.record_history = record_history
        self.history_frames: list[ParticleHistoryFrame] = []
        self._last_ancestors: tuple[int, ...] = ()
        self.last_diagnostics = InferenceDiagnostics()
        self.reset_from_state(state)

    def reset_from_state(
        self,
        state: GameState,
        *,
        target_size: int | None = None,
        event: dict[str, Any] | None = None,
    ) -> None:
        """Sample from current hard information, optionally conditioning a new event."""
        self.opponents = tuple(seat for seat in state.seats if seat != "self")
        self.current_stage = assess_stage(state).stage
        self.inference_event_index = 0
        self.temporal_draw_probabilities = {}
        pool = from_counts(state.unknown_counts())
        required = sum(state.players[seat].concealed_count for seat in self.opponents)
        if required + state.wall_remaining != len(pool):
            raise ValueError(
                "未知牌数量不守恒："
                f"对手暗牌 {required} + 牌墙 {state.wall_remaining} != 未知牌 {len(pool)}"
            )
        target = max(100, min(self.max_size, target_size or self.base_size))
        forbidden: dict[str, str] = {}
        if event and event.get("type") == "discard" and event.get("player") in self.opponents:
            seat = event["player"]
            dingque = state.players[seat].dingque
            if dingque and tile_suit(event["tile"]) != dingque:
                # A legal non-dingque discard proves that no dingque tile was
                # left in this hand at this exact post-discard moment.
                forbidden[seat] = dingque

        self.particles = []
        for _ in range(target):
            remaining = pool.copy()
            hands: dict[str, list[int]] = {}
            constrained = [seat for seat in self.opponents if seat in forbidden]
            unconstrained = [seat for seat in self.opponents if seat not in forbidden]
            for seat in constrained + unconstrained:
                count = state.players[seat].concealed_count
                if seat in forbidden:
                    eligible = [index for index, tile in enumerate(remaining) if tile_suit(tile) != forbidden[seat]]
                    if len(eligible) < count:
                        raise InferenceDegenerated("确定性定缺条件下无法重建暗牌")
                    chosen_indices = sorted(self.random.sample(eligible, count), reverse=True)
                    hand = [remaining.pop(index) for index in chosen_indices]
                else:
                    chosen_indices = sorted(self.random.sample(range(len(remaining)), count), reverse=True)
                    hand = [remaining.pop(index) for index in chosen_indices]
                hands[seat] = hand
            strategies = {
                seat: self.strategy_model.initial(hands[seat], state, seat)
                for seat in self.opponents
            }
            layouts = {
                seat: self.layout_model.initial()
                for seat in self.opponents
            }
            layout_styles = {
                seat: self.layout_model.sample_style(layouts[seat], self.random)
                for seat in self.opponents
            }
            rows = (
                {
                    seat: self.layout_model.initial_row(
                        hands[seat], layout_styles[seat], self.random
                    )
                    for seat in self.opponents
                }
                if self.position_mode != PositionMode.NONE
                else {}
            )
            self.particles.append(
                Particle(
                    hands=hands,
                    wall=remaining,
                    weight=1 / target,
                    strategies=strategies,
                    layouts=layouts,
                    rows=rows,
                    layout_styles=layout_styles,
                    position_history={seat: [] for seat in self.opponents},
                )
            )

        self.size = target
        unique = self.unique_particle_count()
        self.last_diagnostics = InferenceDiagnostics(
            event="conditional-reset" if event else "init",
            particle_count=target,
            posterior_ess=float(target),
            survival_ratio=1.0,
            unique_before=unique,
            unique_after=unique,
            target_count=target,
        )
        if self.record_history:
            self.history_frames = []
            self._append_history("conditional-reset" if event else "init", tuple(range(target)))

    def observe(
        self,
        event: dict[str, Any],
        state: GameState,
        post_state: GameState | None = None,
    ) -> None:
        """Update weights to the posterior, then adaptively sample from it.

        ``state`` is the pre-event state. ``post_state`` supplies current hard
        constraints for diversity-restoring moves when called by GameSession.
        """
        kind = event["type"]
        player = event.get("player")
        self.inference_event_index += 1
        prior_count = len(self.particles)
        self._observation_hits = None

        if kind == "draw":
            if state.last_discard is not None and self.use_absence_evidence:
                self._observe_closed_response_window(state)
            self._observe_draw(player, event.get("tile"), event.get("insert"), state)
        elif kind == "discard" and player != "self":
            self._observe_discard(player, event["tile"], state, event.get("slot"))
        elif kind == "peng" and player != "self":
            self._observe_remove(player, event["tile"], 2, "peng", state)
        elif kind == "gang" and player != "self":
            amount = {"ming": 3, "an": 4, "add": 1}[event["kind"]]
            self._observe_remove(player, event["tile"], amount, "gang", state)
        elif kind == "pass_hu" and player != "self":
            tile = event.get("tile")
            if tile is None:
                if state.last_discard is None:
                    raise ValueError("当前没有可以响应的弃牌")
                tile = state.last_discard[1]
            self._observe_pass_hu(player, tile, state)
        elif kind == "dingque" and player in self.opponents:
            strategy_state = post_state or state
            for particle in self.particles:
                if particle.weight <= 0:
                    continue
                particle.strategies[player] = self.strategy_model.predict(
                    particle.strategies.get(player),
                    particle.hands[player],
                    strategy_state,
                    player,
                )

        if kind not in {"draw", "discard", "peng", "gang", "pass_hu"}:
            return

        stage_state = post_state or state
        new_stage = assess_stage(stage_state).stage
        if new_stage > self.current_stage:
            self._apply_stage_prior(stage_state, new_stage)
            self.current_stage = new_stage

        surviving = sum(1 for particle in self.particles if particle.weight > 0)
        survival_ratio = surviving / prior_count if prior_count else 0.0
        self._normalize_or_fail()
        posterior_ess = self.effective_sample_size()
        unique_before = self.unique_particle_count(positive_only=True)
        target = self._adaptive_target(
            kind,
            prior_count,
            posterior_ess,
            survival_ratio,
            unique_before,
        )
        should_resample = posterior_ess < prior_count * 0.62 or target != prior_count
        if should_resample:
            self._resample(target, event, post_state or state)
        else:
            self.size = len(self.particles)
            self._last_ancestors = tuple(range(len(self.particles)))

        unique_after = self.unique_particle_count()
        self.last_diagnostics = InferenceDiagnostics(
            event=kind,
            particle_count=len(self.particles),
            posterior_ess=posterior_ess,
            survival_ratio=survival_ratio,
            unique_before=unique_before,
            unique_after=unique_after,
            resampled=should_resample,
            target_count=target,
            observation_hits=self._observation_hits,
        )
        if self.record_history:
            self._append_history(kind, self._last_ancestors)

    def _observe_closed_response_window(self, state: GameState) -> None:
        """Use the absence of hu/peng/gang before the next draw as soft evidence."""
        if state.last_discard is None:
            return
        source, tile = state.last_discard
        for particle in self.particles:
            if particle.weight <= 0:
                continue
            for seat in self.opponents:
                player = state.players[seat]
                if seat == source or not player.active:
                    continue
                hand = particle.hands[seat]
                prior = self.strategy_model.predict(
                    particle.strategies.get(seat), hand, state, seat
                )
                likelihoods = {mode: 1.0 for mode in STRATEGY_MODES}
                count = hand.count(tile)
                if count >= 2 and (not player.dingque or tile_suit(tile) != player.dingque):
                    peng = self.strategy_model.call_likelihoods(tile=tile, call="peng")
                    for mode in STRATEGY_MODES:
                        likelihoods[mode] *= max(0.02, 1.0 - peng[mode])
                if count >= 3 and (not player.dingque or tile_suit(tile) != player.dingque):
                    gang = self.strategy_model.call_likelihoods(tile=tile, call="gang")
                    for mode in STRATEGY_MODES:
                        likelihoods[mode] *= max(0.02, 1.0 - gang[mode])
                can_win = count < 4 and is_win(
                    hand + [tile], player.open_meld_count, player.dingque
                )
                if can_win and seat not in state.passed_hu:
                    route_values = self.strategy_model.route_values(hand, state, seat)
                    passes = self.strategy_model.pass_hu_likelihoods(
                        can_win=True,
                        future_value=max(route_values.values()),
                        route_values=route_values,
                    )
                    for mode in STRATEGY_MODES:
                        likelihoods[mode] *= passes[mode]
                tempered = {
                    mode: max(1e-12, value) ** 0.25
                    for mode, value in likelihoods.items()
                }
                marginal, posterior = self.strategy_model.update_from_action(
                    prior, tempered
                )
                particle.weight *= marginal
                particle.strategies[seat] = posterior

    def _observe_draw(
        self,
        player: str,
        known_tile: int | None,
        insertion: str | int | None = None,
        state: GameState | None = None,
    ) -> None:
        if player == "self":
            if known_tile is None:
                raise ValueError("己方摸牌必须已知")
            for particle in self.particles:
                if particle.weight <= 0:
                    continue
                count = particle.wall.count(known_tile)
                if not count:
                    particle.weight = 0.0
                    continue
                particle.weight *= count / len(particle.wall)
                particle.wall.remove(known_tile)
            return

        # The drawn tile is hidden. Sampling it is the particle transition.
        for particle in self.particles:
            if particle.weight <= 0:
                continue
            if not particle.wall:
                particle.weight = 0.0
                continue
            index = self.random.randrange(len(particle.wall))
            tile = particle.wall.pop(index)
            hand = particle.hands[player]
            hand_before = hand.copy()
            previous_copies = hand_before.count(tile)
            hand.append(tile)
            if insertion is not None:
                prior = particle.layouts.get(player) or self.layout_model.initial()
                marginal, posterior = self.layout_model.insertion_update(
                    prior,
                    hand_before,
                    tile,
                    insertion,
                )
                particle.weight *= marginal
                particle.layouts[player] = posterior
            gap = None
            if insertion is not None:
                gap = self.layout_model._parse_position(insertion, prefix="g")
            row: list[int] = []
            if self.position_mode != PositionMode.NONE:
                row = particle.rows.setdefault(player, hand_before.copy())
                style = particle.layout_styles.get(player, "random")
                if gap is None:
                    expected_gaps = self.layout_model.expected_insertion_gaps(
                        row, tile, style
                    )
                    gap = self.random.choice(expected_gaps)
                gap = max(0, min(len(row), gap))
                row.insert(gap, tile)
                particle.position_history.setdefault(player, []).append(
                    {"type": "draw", "tile": tile, "gap": gap}
                )
                route_prior = (
                    self.strategy_model.predict(
                        particle.strategies.get(player),
                        hand,
                        state,
                        player,
                    )
                    if state is not None
                    else particle.strategies.get(player)
                )
                if route_prior:
                    route_likelihoods = self.strategy_model.position_route_likelihoods(
                        event_type="draw", tile=tile, row=row
                    )
                    marginal_route, route_posterior = self.strategy_model.update_from_action(
                        route_prior, route_likelihoods
                    )
                    particle.weight *= marginal_route ** self.layout_model.evidence_power
                    particle.strategies[player] = route_posterior
            particle.recent_draws[player] = (
                tile,
                gap,
                self.inference_event_index,
                previous_copies,
            )

    def _observe_discard(
        self,
        player: str,
        tile: int,
        state: GameState,
        slot: int | None = None,
    ) -> None:
        compatible = 0
        same_draw_weight = 0.0
        total_updated_weight = 0.0
        for particle in self.particles:
            if particle.weight <= 0:
                continue
            hand = particle.hands[player]
            if tile not in hand:
                particle.weight = 0.0
                continue
            prior = self.strategy_model.predict(
                particle.strategies.get(player),
                hand,
                state,
                player,
            )
            likelihood, posterior = self._discard_likelihood_and_routes(
                hand,
                tile,
                state,
                player,
                prior,
            )
            row = (
                particle.rows.setdefault(player, hand.copy())
                if self.position_mode != PositionMode.NONE
                else []
            )
            row_candidates = [index for index, value in enumerate(row) if value == tile]
            removal_index = row_candidates[0] if row_candidates else 0
            if slot is not None:
                layout_prior = particle.layouts.get(player) or self.layout_model.initial()
                position_likelihood, layout_posterior = self.layout_model.discard_update(
                    layout_prior,
                    hand,
                    tile,
                    slot,
                )
                likelihood *= position_likelihood
                particle.layouts[player] = layout_posterior
                if self.position_mode == PositionMode.STRONG:
                    ordered_likelihood, removal_index = self.layout_model.ordered_discard_likelihood(
                        row, tile, slot
                    )
                    likelihood *= ordered_likelihood ** self.layout_model.evidence_power
            recent = particle.recent_draws.get(player)
            same_as_recent_draw = bool(recent and recent[0] == tile)
            if recent is not None:
                likelihood *= self._temporal_discard_likelihood(
                    recent,
                    tile,
                    slot,
                    len(hand),
                )
            if self.position_mode != PositionMode.NONE:
                route_likelihoods = self.strategy_model.position_route_likelihoods(
                    event_type="discard", tile=tile, row=row, slot=slot
                )
                route_marginal, posterior = self.strategy_model.update_from_action(
                    posterior, route_likelihoods
                )
                likelihood *= route_marginal ** self.layout_model.evidence_power
            if likelihood <= 0:
                particle.weight = 0.0
                continue
            particle.weight *= likelihood
            total_updated_weight += particle.weight
            if same_as_recent_draw:
                same_draw_weight += particle.weight
            particle.strategies[player] = posterior
            hand.remove(tile)
            if row:
                if removal_index >= len(row) or row[removal_index] != tile:
                    candidates = [index for index, value in enumerate(row) if value == tile]
                    if candidates:
                        removal_index = min(
                            candidates,
                            key=lambda index: abs(index - min(removal_index, len(row) - 1)),
                        )
                if 0 <= removal_index < len(row):
                    row.pop(removal_index)
            if self.position_mode != PositionMode.NONE:
                particle.position_history.setdefault(player, []).append(
                    {"type": "discard", "tile": tile, "slot": slot}
                )
            particle.recent_draws.pop(player, None)
            compatible += 1
        self._observation_hits = compatible
        if total_updated_weight > 0:
            self.temporal_draw_probabilities[player] = same_draw_weight / total_updated_weight

    def _temporal_discard_likelihood(
        self,
        recent: tuple[int, int | None, int, int],
        discarded_tile: int,
        slot: int | None,
        hand_size: int,
    ) -> float:
        drawn_tile, insertion_gap, _event_index, previous_copies = recent
        same_tile = drawn_tile == discarded_tile
        if same_tile and previous_copies > 0:
            # The observed value may be an older identical copy, so its slot
            # does not identify the newly drawn physical tile.
            raw = 0.52
        elif slot is None or insertion_gap is None:
            raw = 0.55 if same_tile else 0.45
        else:
            expected_slot = insertion_gap + 1
            distance = abs(slot - expected_slot)
            near = math.exp(-distance / 1.25)
            if same_tile:
                raw = 0.10 + 0.85 * near
            else:
                raw = 0.90 - 0.75 * near
            raw = max(0.02, min(0.98, raw))
        # Temper noisy physical observations so one mistaken slot cannot erase a hand.
        if self.position_mode == PositionMode.NONE:
            return 1.0
        return raw ** self.layout_model.settings.temporal_evidence_power

    def _observe_remove(
        self,
        player: str,
        tile: int,
        amount: int,
        call: str,
        state: GameState,
    ) -> None:
        compatible = 0
        for particle in self.particles:
            if particle.weight <= 0:
                continue
            hand = particle.hands[player]
            if hand.count(tile) < amount:
                particle.weight = 0.0
                continue
            for _ in range(amount):
                hand.remove(tile)
            row = (
                particle.rows.setdefault(player, hand.copy())
                if self.position_mode != PositionMode.NONE
                else []
            )
            for _ in range(amount):
                candidates = [index for index, value in enumerate(row) if value == tile]
                if candidates:
                    row.pop(candidates[0])
            if self.position_mode != PositionMode.NONE:
                particle.position_history.setdefault(player, []).append(
                    {"type": "remove", "tile": tile, "amount": amount}
                )
            prior = self.strategy_model.predict(
                particle.strategies.get(player),
                hand,
                state,
                player,
            )
            particle.strategies[player] = self.strategy_model.condition_on_call(
                prior,
                tile=tile,
                call=call,
            )
            compatible += 1
        self._observation_hits = compatible

    def _observe_pass_hu(self, player: str, tile: int, state: GameState) -> None:
        """Jointly update hand and strategy beliefs after a declined win."""
        player_state = state.players[player]
        meld_tiles = [
            meld.tile
            for meld in player_state.melds
            for _ in range(meld.size)
        ]
        winning_candidates = 0
        for particle in self.particles:
            if particle.weight <= 0:
                continue
            hand = particle.hands[player]
            can_win = is_win(
                hand + [tile],
                player_state.open_meld_count,
                player_state.dingque,
            )
            if can_win:
                winning_candidates += 1
            future_value = self._big_hand_potential(
                hand,
                meld_tiles,
                player_state.open_meld_count,
            )
            prior = self.strategy_model.predict(
                particle.strategies.get(player),
                hand,
                state,
                player,
            )
            likelihoods = self.strategy_model.pass_hu_likelihoods(
                can_win=can_win,
                future_value=future_value,
                route_values=self.strategy_model.route_values(hand, state, player),
            )
            marginal, posterior = self.strategy_model.update_from_action(prior, likelihoods)
            particle.weight *= marginal
            particle.strategies[player] = posterior
        self._observation_hits = winning_candidates

    def _apply_stage_prior(self, state: GameState, stage: RoundStage) -> None:
        for particle in self.particles:
            if particle.weight <= 0:
                continue
            likelihood = 1.0
            for seat in self.opponents:
                player = state.players[seat]
                if not player.active:
                    continue
                likelihood *= self.stage_model.likelihood(
                    particle.hands[seat],
                    player.open_meld_count,
                    stage,
                )
            particle.weight *= likelihood

    @staticmethod
    def _big_hand_potential(hand: list[int], meld_tiles: list[int], open_melds: int) -> float:
        all_tiles = hand + meld_tiles
        suit_counts = [sum(1 for tile in all_tiles if tile // 9 == suit) for suit in range(3)]
        total = sum(suit_counts) or 1
        dominant_ratio = max(suit_counts) / total
        pure_suit_route = max(0.0, min(1.0, (dominant_ratio - 0.5) * 2.0))

        counts = to_counts(hand)
        if open_melds == 0:
            pair_units = sum(count // 2 for count in counts)
            seven_pairs_route = min(1.0, pair_units / 6.0)
            root_route = min(1.0, sum(count // 3 for count in counts) / 2.0)
        else:
            seven_pairs_route = 0.0
            root_route = 0.0

        triplets = sum(count // 3 for count in counts)
        pairs = sum(1 for count in counts if count >= 2)
        all_pongs_route = min(1.0, (open_melds + triplets + 0.45 * pairs) / 4.0)
        golden_hook_route = open_melds / 4.0
        return max(
            pure_suit_route,
            seven_pairs_route,
            0.8 * root_route,
            all_pongs_route,
            golden_hook_route,
        )

    def discard_mode_likelihoods(
        self,
        hand: list[int],
        observed: int,
        state: GameState,
        seat: str,
    ) -> dict[str, float]:
        uniform = {mode: 1 / len(STRATEGY_MODES) for mode in STRATEGY_MODES}
        marginal, posterior = self._discard_likelihood_and_routes(
            hand,
            observed,
            state,
            seat,
            uniform,
        )
        return {
            mode: posterior[mode] * marginal / uniform[mode]
            for mode in STRATEGY_MODES
        }

    def _discard_likelihood(
        self,
        hand: list[int],
        observed: int,
        state: GameState,
        seat: str,
    ) -> float:
        """Backward-compatible marginal likelihood for one observed discard."""
        prior = self.strategy_model.initial(hand, state, seat)
        likelihood, _ = self._discard_likelihood_and_routes(
            hand,
            observed,
            state,
            seat,
            prior,
        )
        return likelihood

    def _discard_likelihood_and_routes(
        self,
        hand: list[int],
        observed: int,
        state: GameState,
        seat: str,
        route_prior: dict[str, float],
    ) -> tuple[float, dict[str, float]]:
        """Marginalize discard likelihood over the player's latent strategy."""
        player = state.players[seat]
        dingque = player.dingque
        if dingque and any(tile_suit(tile) == dingque for tile in hand):
            legal = sorted({tile for tile in hand if tile_suit(tile) == dingque})
        else:
            legal = sorted(set(hand))
        if observed not in legal:
            return 0.0, route_prior

        remaining_counts, unseen_slots, wall_slots = self._opponent_view_distribution(
            hand,
            state,
        )
        features: dict[int, DiscardFeatures] = {}
        for candidate in legal:
            reduced = hand.copy()
            reduced.remove(candidate)
            (
                steps_from_ready,
                progress_probability,
                expected_live_wall_copies,
                _improving_tiles,
            ) = _one_draw_progress(
                to_counts(reduced),
                remaining_counts,
                unseen_slots,
                wall_slots,
                player.open_meld_count,
                dingque,
            )
            features[candidate] = DiscardFeatures(
                tile=candidate,
                hand_after=tuple(sorted(reduced)),
                steps=steps_from_ready,
                progress_probability=progress_probability,
                expected_live_wall_copies=expected_live_wall_copies,
                discardability=self._discardability_from_local_shape(hand, candidate),
            )

        action_probabilities = self.strategy_model.discard_action_probabilities(
            features,
            state,
            seat,
        )
        route_likelihoods = {
            mode: action_probabilities[mode][observed]
            for mode in STRATEGY_MODES
        }
        return self.strategy_model.update_from_action(route_prior, route_likelihoods)

    @staticmethod
    def _opponent_view_distribution(
        hand: list[int],
        state: GameState,
    ) -> tuple[tuple[int, ...], int, int]:
        """Return unseen tile counts from this player's information perspective.

        The solver's own hand and sampled particle wall are intentionally not
        used: the acting opponent cannot see them. Public tiles and the
        candidate opponent hand are the only removed tiles.
        """
        hand_counts = to_counts(hand)
        remaining: list[int] = []
        for tile in range(27):
            count = 4 - state.revealed_counts[tile] - hand_counts[tile]
            if count < 0:
                raise ValueError("候选对手手牌与公开牌数量冲突")
            remaining.append(count)
        unseen_slots = sum(remaining)
        wall_slots = min(state.wall_remaining, unseen_slots)
        return tuple(remaining), unseen_slots, wall_slots

    @staticmethod
    def _discardability_from_local_shape(hand: list[int], tile: int) -> float:
        """Higher means the tile has fewer nearby partners and is easier to discard."""
        score = 0.0
        if hand.count(tile) == 1:
            score += 1.0
        rank = tile_rank(tile)
        suit = tile_suit(tile)
        neighbours = 0
        for other in set(hand):
            if other == tile or tile_suit(other) != suit:
                continue
            distance = abs(tile_rank(other) - rank)
            if distance <= 2:
                neighbours += 1
        score += max(0, 2 - neighbours) * 0.7
        if rank in {1, 9}:
            score += 0.3
        return score

    def _normalize_or_fail(self) -> None:
        total = sum(particle.weight for particle in self.particles)
        if total <= 0:
            raise InferenceDegenerated("所有候选暗牌都与新事件冲突")
        for particle in self.particles:
            particle.weight /= total

    def effective_sample_size(self) -> float:
        denominator = sum(particle.weight**2 for particle in self.particles)
        return 1.0 / denominator if denominator else 0.0

    def unique_particle_count(self, *, positive_only: bool = False) -> int:
        return len(
            {
                particle.signature()
                for particle in self.particles
                if not positive_only or particle.weight > 0
            }
        )

    def _adaptive_target(
        self,
        kind: str,
        current: int,
        posterior_ess: float,
        survival_ratio: float,
        unique_count: int,
    ) -> int:
        ess_ratio = posterior_ess / current if current else 0.0
        unique_ratio = unique_count / current if current else 0.0
        quality = min(ess_ratio, survival_ratio, unique_ratio)

        if quality < 0.05:
            target = min(self.max_size, max(self.base_size, current * 3))
        elif quality < 0.15:
            target = min(self.max_size, max(self.base_size, current * 2))
        elif quality < 0.25:
            target = min(self.max_size, max(self.base_size, int(current * 1.5)))
        else:
            target = current

        # A rare observed call/discard needs more posterior support. Passing hu
        # is reported separately because ordinary expansion cannot replace a
        # dedicated winning-template sampler.
        if kind in {"discard", "peng", "gang"} and self._observation_hits is not None:
            if 0 < self._observation_hits < 64:
                target = min(self.max_size, max(target, current * 2))

        if quality > 0.82 and current > self.base_size:
            self.stable_events += 1
            if self.stable_events >= 4:
                target = max(self.base_size, int(current * 0.75))
                self.stable_events = 0
        else:
            self.stable_events = 0
        return max(self.base_size, min(self.max_size, int(target)))

    def _posterior_profile(self) -> dict[str, list[float]]:
        profile = {location: [0.0] * 27 for location in (*self.opponents, "wall")}
        for particle in self.particles:
            if particle.weight <= 0:
                continue
            for seat in self.opponents:
                for tile in particle.hands[seat]:
                    profile[seat][tile] += particle.weight
            for tile in particle.wall:
                profile["wall"][tile] += particle.weight
        return profile

    def _resample(self, target_size: int, event: dict[str, Any], state: GameState) -> None:
        profile = self._posterior_profile()
        cumulative: list[float] = []
        running = 0.0
        for particle in self.particles:
            running += particle.weight
            cumulative.append(running)

        step = 1.0 / target_size
        cursor = self.random.random() * step
        selected: list[Particle] = []
        ancestors: list[int] = []
        source = 0
        for _ in range(target_size):
            while source < len(self.particles) - 1 and cursor > cumulative[source]:
                source += 1
            clone = self.particles[source].clone()
            clone.weight = step
            selected.append(clone)
            ancestors.append(source)
            cursor += step

        # Duplicates carry no new information. Move duplicate copies through
        # hidden-state space with swaps accepted under a factorized posterior
        # approximation. Tile totals and every hand size remain exact.
        seen: set[tuple[tuple[int, ...], ...]] = set()
        for particle in selected:
            signature = particle.signature()
            if signature in seen:
                self._rejuvenate_particle(particle, profile, event, state, steps=2)
            seen.add(particle.signature())

        self.particles = selected
        self.size = target_size
        self._last_ancestors = tuple(ancestors)

    def _append_history(self, event: str, ancestors: tuple[int, ...]) -> None:
        self.history_frames.append(
            ParticleHistoryFrame(
                event=event,
                particles=tuple(particle.clone() for particle in self.particles),
                ancestors=ancestors,
            )
        )

    def _rejuvenate_particle(
        self,
        particle: Particle,
        profile: dict[str, list[float]],
        event: dict[str, Any],
        state: GameState,
        *,
        steps: int,
    ) -> None:
        locations = (*self.opponents, "wall")
        for _ in range(steps):
            first, second = self.random.sample(locations, 2)
            first_tiles = particle.wall if first == "wall" else particle.hands[first]
            second_tiles = particle.wall if second == "wall" else particle.hands[second]
            if not first_tiles or not second_tiles:
                continue
            first_index = self.random.randrange(len(first_tiles))
            second_index = self.random.randrange(len(second_tiles))
            if first_tiles[first_index] == second_tiles[second_index]:
                continue

            before = self._location_log_score(first_tiles, profile[first])
            before += self._location_log_score(second_tiles, profile[second])
            if self.position_mode == PositionMode.STRONG:
                for location in (first, second):
                    if location == "wall" or particle.layout_styles.get(location) == "random":
                        continue
                    _, replay_likelihood = self.layout_model.replay_history(
                        particle.hands[location],
                        particle.position_history.get(location, []),
                        particle.layout_styles[location],
                        self.random,
                    )
                    before += self.layout_model.evidence_power * math.log(
                        max(1e-300, replay_likelihood)
                    )
            first_tiles[first_index], second_tiles[second_index] = (
                second_tiles[second_index],
                first_tiles[first_index],
            )
            if not self._mutation_respects_hard_information(particle, event, state):
                first_tiles[first_index], second_tiles[second_index] = (
                    second_tiles[second_index],
                    first_tiles[first_index],
                )
                continue
            after = self._location_log_score(first_tiles, profile[first])
            after += self._location_log_score(second_tiles, profile[second])
            proposed_rows: dict[str, list[int]] = {}
            if self.position_mode == PositionMode.STRONG:
                for location in (first, second):
                    if location == "wall" or particle.layout_styles.get(location) == "random":
                        continue
                    proposed_row, replay_likelihood = self.layout_model.replay_history(
                        particle.hands[location],
                        particle.position_history.get(location, []),
                        particle.layout_styles[location],
                        self.random,
                    )
                    proposed_rows[location] = proposed_row
                    after += self.layout_model.evidence_power * math.log(
                        max(1e-300, replay_likelihood)
                    )
            if after < before and self.random.random() >= math.exp(max(-30.0, after - before)):
                first_tiles[first_index], second_tiles[second_index] = (
                    second_tiles[second_index],
                    first_tiles[first_index],
                )
                continue
            for location, proposed_row in proposed_rows.items():
                particle.rows[location] = proposed_row
            for location in (first, second):
                if location == "wall":
                    continue
                previous = particle.strategies.get(location) or self.strategy_model.initial(
                    particle.hands[location], state, location
                )
                particle.strategies[location] = self.strategy_model.blend_after_hand_mutation(
                    previous,
                    particle.hands[location],
                    state,
                    location,
                )

    @staticmethod
    def _location_log_score(tiles: list[int], expected_counts: list[float]) -> float:
        counts = [0] * 27
        for tile in tiles:
            counts[tile] += 1
        denominator = sum(expected_counts) + 27 * 0.15
        score = 0.0
        for tile, count in enumerate(counts):
            if not count:
                continue
            probability = (expected_counts[tile] + 0.15) / denominator
            score += count * math.log(probability) - math.lgamma(count + 1)
        return score

    @staticmethod
    def _mutation_respects_hard_information(
        particle: Particle,
        event: dict[str, Any],
        state: GameState,
    ) -> bool:
        if (
            event.get("type") != "discard"
            or event.get("player") == "self"
            or event.get("player") not in state.players
        ):
            return True
        seat = event["player"]
        dingque = state.players[seat].dingque
        if not dingque or tile_suit(event["tile"]) == dingque:
            return True
        return not any(tile_suit(tile) == dingque for tile in particle.hands[seat])

    def expected_wall_counts(self) -> list[float]:
        result = [0.0] * 27
        for particle in self.particles:
            counts = [0] * 27
            for tile in particle.wall:
                counts[tile] += 1
            for tile, count in enumerate(counts):
                result[tile] += particle.weight * count
        return result

    def tile_possession(self, seat: str, tile: int) -> dict[int, float]:
        distribution = {amount: 0.0 for amount in range(5)}
        for particle in self.particles:
            distribution[particle.hands[seat].count(tile)] += particle.weight
        return {amount: probability for amount, probability in distribution.items() if probability > 1e-9}

    def discard_distribution_for_hand(
        self,
        hand: list[int],
        state: GameState,
        seat: str,
        route_prior: dict[str, float],
    ) -> dict[int, float]:
        player = state.players[seat]
        if player.dingque and any(tile_suit(tile) == player.dingque for tile in hand):
            legal = sorted({tile for tile in hand if tile_suit(tile) == player.dingque})
        else:
            legal = sorted(set(hand))
        result: dict[int, float] = {}
        for tile in legal:
            likelihood, _ = self._discard_likelihood_and_routes(
                hand,
                tile,
                state,
                seat,
                route_prior,
            )
            result[tile] = likelihood
        total = sum(result.values())
        if total <= 0:
            return {tile: 1 / len(legal) for tile in legal}
        return {tile: value / total for tile, value in result.items()}

    def predict_uniform_discard_distribution(self, seat: str, state: GameState) -> dict[int, float]:
        """Random-action baseline marginalized over the same hidden-hand posterior."""
        if seat not in self.opponents:
            raise ValueError("只能预测对手弃牌")
        result: dict[int, float] = {}
        for particle in self.particles:
            if particle.weight <= 0:
                continue
            hand = particle.hands[seat]
            player = state.players[seat]
            if player.dingque and any(tile_suit(tile) == player.dingque for tile in hand):
                legal = sorted({tile for tile in hand if tile_suit(tile) == player.dingque})
            else:
                legal = sorted(set(hand))
            probability = particle.weight / len(legal)
            for tile in legal:
                result[tile] = result.get(tile, 0.0) + probability
        total = sum(result.values())
        if total <= 0:
            return {}
        return {tile: probability / total for tile, probability in result.items()}

    def predict_discard_distribution(self, seat: str, state: GameState) -> dict[int, float]:
        """Posterior predictive distribution for an opponent's next discard."""
        if seat not in self.opponents:
            raise ValueError("只能预测对手弃牌")
        result: dict[int, float] = {}
        for particle in self.particles:
            if particle.weight <= 0:
                continue
            hand = particle.hands[seat]
            prior = self.strategy_model.predict(
                particle.strategies.get(seat),
                hand,
                state,
                seat,
            )
            distribution = self.discard_distribution_for_hand(
                hand,
                state,
                seat,
                prior,
            )
            for tile, likelihood in distribution.items():
                result[tile] = result.get(tile, 0.0) + particle.weight * likelihood
        total = sum(result.values())
        if total <= 0:
            return {}
        return {tile: probability / total for tile, probability in result.items()}

    def position_composition(self, seat: str) -> dict[str, Any]:
        if seat not in self.opponents:
            raise ValueError("只能查询对手位置组成")
        expected_suits = {suit: 0.0 for suit in "mps"}
        max_slots = max((len(particle.rows.get(seat, [])) for particle in self.particles), default=0)
        zones = [{suit: 0.0 for suit in "mps"} for _ in range(max_slots)]
        slot_weights = [0.0] * max_slots
        for particle in self.particles:
            for tile in particle.hands[seat]:
                expected_suits[tile_suit(tile)] += particle.weight
            row = particle.rows.get(seat, [])
            for slot, tile in enumerate(row):
                zones[slot][tile_suit(tile)] += particle.weight
                slot_weights[slot] += particle.weight
        normalized_zones = [
            {
                suit: values[suit] / slot_weights[index] if slot_weights[index] else 0.0
                for suit in "mps"
            }
            for index, values in enumerate(zones)
        ]
        return {"expected_suit_counts": expected_suits, "slot_suit_probabilities": normalized_zones}

    def layout_probabilities(self, seat: str) -> dict[str, float]:
        if seat not in self.opponents:
            raise ValueError("只能查询对手理牌模式")
        result = {hypothesis: 0.0 for hypothesis in LAYOUT_HYPOTHESES}
        for particle in self.particles:
            probabilities = particle.layouts.get(seat) or self.layout_model.initial()
            for hypothesis in LAYOUT_HYPOTHESES:
                result[hypothesis] += particle.weight * probabilities.get(hypothesis, 0.0)
        total = sum(result.values())
        if total <= 0:
            return self.layout_model.initial()
        return {hypothesis: value / total for hypothesis, value in result.items()}

    def strategy_probabilities(self, seat: str) -> dict[str, float]:
        if seat not in self.opponents:
            raise ValueError("只能查询对手策略概率")
        result = {mode: 0.0 for mode in STRATEGY_MODES}
        for particle in self.particles:
            probabilities = particle.strategies.get(seat)
            if probabilities is None:
                probabilities = {mode: 1 / len(STRATEGY_MODES) for mode in STRATEGY_MODES}
            for mode in STRATEGY_MODES:
                result[mode] += particle.weight * probabilities.get(mode, 0.0)
        total = sum(result.values())
        if total <= 0:
            return {mode: 1 / len(STRATEGY_MODES) for mode in STRATEGY_MODES}
        return {mode: value / total for mode, value in result.items()}

    def winning_template_prior(
        self,
        seat: str,
        winning_tile: int,
        state: GameState,
    ) -> tuple[float, int]:
        player = state.players[seat]
        available = state.unknown_counts()
        templates = feasible_winning_templates(
            winning_tile,
            available,
            open_melds=player.open_meld_count,
            dingque=player.dingque,
            concealed_count=player.concealed_count,
        )
        probability = template_prior_probability(
            templates,
            available,
            player.concealed_count,
        )
        return probability, len(templates)

    def conditional_winning_particles(
        self,
        seat: str,
        winning_tile: int,
        state: GameState,
        *,
        count: int = 100,
    ) -> list[Particle]:
        """Generate hidden worlds conditional on one opponent waiting on a tile."""
        if seat not in self.opponents:
            raise ValueError("条件胡牌粒子只能为对手生成")
        player = state.players[seat]
        available = state.unknown_counts()
        templates = feasible_winning_templates(
            winning_tile,
            available,
            open_melds=player.open_meld_count,
            dingque=player.dingque,
            concealed_count=player.concealed_count,
        )
        if not templates:
            return []
        result: list[Particle] = []
        for _ in range(count):
            template = sample_conditional_template(templates, available, self.random)
            remaining_counts = [available[tile] - template[tile] for tile in range(27)]
            remaining = from_counts(remaining_counts)
            self.random.shuffle(remaining)
            hands = {seat: [tile for tile, amount in enumerate(template) for _ in range(amount)]}
            offset = 0
            for other in self.opponents:
                if other == seat:
                    continue
                hand_size = state.players[other].concealed_count
                hands[other] = remaining[offset : offset + hand_size]
                offset += hand_size
            wall = remaining[offset:]
            strategies = {
                other: self.strategy_model.initial(hands[other], state, other)
                for other in self.opponents
            }
            layouts = {
                other: self.layout_model.initial()
                for other in self.opponents
            }
            styles = {
                other: self.layout_model.sample_style(layouts[other], self.random)
                for other in self.opponents
            }
            rows = (
                {
                    other: self.layout_model.initial_row(
                        hands[other], styles[other], self.random
                    )
                    for other in self.opponents
                }
                if self.position_mode != PositionMode.NONE
                else {}
            )
            result.append(
                Particle(
                    hands=hands,
                    wall=wall,
                    weight=1 / count,
                    strategies=strategies,
                    layouts=layouts,
                    rows=rows,
                    layout_styles=styles,
                    position_history={other: [] for other in self.opponents},
                )
            )
        return result

    def discard_risk(self, tile: int, state: GameState) -> dict[str, Any]:
        per_player = {seat: 0.0 for seat in self.opponents}
        any_win = 0.0
        expected_winners = 0.0
        call_risk = 0.0
        multi_ron = 0.0

        for particle in self.particles:
            winners = 0
            callers = 0
            for seat in self.opponents:
                player = state.players[seat]
                if not player.active:
                    continue
                hand = particle.hands[seat]
                if hand.count(tile) >= 4:
                    # This particle conflicts with the known tile in our hand;
                    # it cannot assign a fifth copy to a winning candidate.
                    continue
                if hand.count(tile) >= 2 and (not player.dingque or tile_suit(tile) != player.dingque):
                    callers += 1
                candidate = hand + [tile]
                if is_win(candidate, player.open_meld_count, player.dingque):
                    winners += 1
                    per_player[seat] += particle.weight
            if winners:
                any_win += particle.weight
                expected_winners += winners * particle.weight
            if winners >= 2:
                multi_ron += particle.weight
            if callers:
                call_risk += particle.weight

        return {
            "any_win": any_win,
            "expected_winners": expected_winners,
            "multi_ron": multi_ron,
            "call": call_risk,
            "per_player": per_player,
        }
