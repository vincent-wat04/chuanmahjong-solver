"""Sequential Monte Carlo model for opponents' concealed tiles."""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from functools import lru_cache
from typing import Any

from .hand import is_win, steps_to_ready
from .rules import GameState
from .scoring import recognize_patterns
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

    def clone(self) -> "Particle":
        return Particle(
            hands={seat: hand.copy() for seat, hand in self.hands.items()},
            wall=self.wall.copy(),
            weight=self.weight,
        )

    def signature(self) -> tuple[tuple[int, ...], ...]:
        # The wall is implied by opponent hands and known tile totals.
        return tuple(
            tuple(sorted(self.hands[seat]))
            for seat in sorted(self.hands)
        )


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
    ):
        if size < 100:
            raise ValueError("粒子数量至少为 100")
        self.base_size = size
        self.max_size = max(size, max_size or min(12_000, size * 4))
        self.size = size
        self.random = random.Random(seed)
        self.particles: list[Particle] = []
        self.opponents = tuple(seat for seat in state.seats if seat != "self")
        self.stable_events = 0
        self._observation_hits: int | None = None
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
            self.particles.append(Particle(hands=hands, wall=remaining, weight=1 / target))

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
        prior_count = len(self.particles)
        self._observation_hits = None

        if kind == "draw":
            self._observe_draw(player, event.get("tile"))
        elif kind == "discard" and player != "self":
            self._observe_discard(player, event["tile"], state)
        elif kind == "peng" and player != "self":
            self._observe_remove(player, event["tile"], 2)
        elif kind == "gang" and player != "self":
            amount = {"ming": 3, "an": 4, "add": 1}[event["kind"]]
            self._observe_remove(player, event["tile"], amount)
        elif kind == "pass_hu" and player != "self":
            tile = event.get("tile")
            if tile is None:
                if state.last_discard is None:
                    raise ValueError("当前没有可以响应的弃牌")
                tile = state.last_discard[1]
            self._observe_pass_hu(player, tile, state)

        if kind not in {"draw", "discard", "peng", "gang", "pass_hu"}:
            return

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

    def _observe_draw(self, player: str, known_tile: int | None) -> None:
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
            particle.hands[player].append(tile)

    def _observe_discard(self, player: str, tile: int, state: GameState) -> None:
        compatible = 0
        for particle in self.particles:
            if particle.weight <= 0:
                continue
            hand = particle.hands[player]
            if tile not in hand:
                particle.weight = 0.0
                continue
            likelihood = self._discard_likelihood(hand, tile, state, player)
            if likelihood <= 0:
                particle.weight = 0.0
                continue
            particle.weight *= likelihood
            hand.remove(tile)
            compatible += 1
        self._observation_hits = compatible

    def _observe_remove(self, player: str, tile: int, amount: int) -> None:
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
            compatible += 1
        self._observation_hits = compatible

    def _observe_pass_hu(self, player: str, tile: int, state: GameState) -> None:
        """Downweight winning hands, while preserving plausible value-chasing passes."""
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
            winning_hand = hand + [tile]
            if not is_win(
                winning_hand,
                player_state.open_meld_count,
                player_state.dingque,
            ):
                # Not declaring hu is almost certain when this particle could
                # not win; leave a little room for input/model errors.
                particle.weight *= 0.995
                continue

            winning_candidates += 1
            future_value = self._big_hand_potential(hand, meld_tiles, player_state.open_meld_count)
            patterns = recognize_patterns(
                winning_hand,
                meld_tiles,
                open_melds=player_state.open_meld_count,
                dingque=player_state.dingque,
            ).patterns
            immediate_value = self._pattern_value(patterns)
            upgrade_room = max(0.0, future_value - 0.65 * immediate_value)
            # 5% unexplained/random pass, plus extra probability when the
            # concealed shape supports a more valuable future hand.
            pass_probability = min(
                0.75,
                0.05 + 0.45 * upgrade_room + 0.15 * future_value,
            )
            particle.weight *= pass_probability
        self._observation_hits = winning_candidates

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

    @staticmethod
    def _pattern_value(patterns: tuple[str, ...]) -> float:
        values = {
            "基本胡": 0.0,
            "碰碰胡": 0.35,
            "七对": 0.45,
            "龙七对": 0.85,
            "清一色": 0.55,
            "金钩钓": 0.70,
        }
        return min(1.0, sum(values.get(pattern, 0.0) for pattern in patterns))

    def _discard_likelihood(
        self,
        hand: list[int],
        observed: int,
        state: GameState,
        seat: str,
    ) -> float:
        """Estimate an observed discard from the acting player's information set."""
        player = state.players[seat]
        dingque = player.dingque
        if dingque and any(tile_suit(tile) == dingque for tile in hand):
            legal = sorted({tile for tile in hand if tile_suit(tile) == dingque})
        else:
            legal = sorted(set(hand))
        if observed not in legal:
            return 0.0

        remaining_counts, unseen_slots, wall_slots = self._opponent_view_distribution(
            hand,
            state,
        )
        utilities: dict[int, float] = {}
        for candidate in legal:
            reduced = hand.copy()
            reduced.remove(candidate)
            reduced_counts = to_counts(reduced)
            (
                steps_from_ready,
                progress_probability,
                expected_live_wall_copies,
                _improving_tiles,
            ) = _one_draw_progress(
                reduced_counts,
                remaining_counts,
                unseen_slots,
                wall_slots,
                player.open_meld_count,
                dingque,
            )
            discardability = self._discardability_from_local_shape(hand, candidate)

            # A zero-live wait receives a strong penalty through log(p). The
            # probability comes from exact whole-hand improvement checks, not
            # local shapes, and uses only information visible to this player.
            log_progress = math.log(max(progress_probability, 1e-8))
            utilities[candidate] = (
                -1.35 * max(0, steps_from_ready)
                + 0.95 * log_progress
                + 0.08 * math.log1p(expected_live_wall_copies)
                + 0.12 * discardability
            )

        peak = max(utilities.values())
        exp_values = {tile: math.exp(value - peak) for tile, value in utilities.items()}
        strategic = exp_values[observed] / sum(exp_values.values())
        # Humans sometimes choose a non-modelled line; never overcommit to one policy.
        random_component = 1.0 / len(legal)
        return 0.9 * strategic + 0.1 * random_component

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
        source = 0
        for _ in range(target_size):
            while source < len(self.particles) - 1 and cursor > cumulative[source]:
                source += 1
            clone = self.particles[source].clone()
            clone.weight = step
            selected.append(clone)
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
            if after < before and self.random.random() >= math.exp(max(-30.0, after - before)):
                first_tiles[first_index], second_tiles[second_index] = (
                    second_tiles[second_index],
                    first_tiles[first_index],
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
