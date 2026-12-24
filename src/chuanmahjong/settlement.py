"""Configurable Sichuan Mahjong scoring and zero-sum settlement."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from typing import Iterable

from .hand import effective_tiles, is_win, steps_to_ready
from .rules import GameState
from .scoring import PatternResult, recognize_patterns
from .tiles import tile_suit, to_counts


@dataclass(frozen=True)
class ScoringRules:
    base_points: int = 1
    fan_cap: int = 4
    self_draw_fan: int = 1
    kong_after_draw_fan: int = 1
    pattern_fans: dict[str, int] = field(
        default_factory=lambda: {
            "基本胡": 0,
            "碰碰胡": 1,
            "七对": 2,
            "龙七对": 3,
            "清一色": 2,
            "金钩钓": 2,
        }
    )
    concealed_gang_payment: int = 2
    exposed_gang_payment: int = 2
    added_gang_payment: int = 1
    flower_pig_fan: int = 4
    ready_penalty_enabled: bool = True


@dataclass(frozen=True)
class WinSettlement:
    winner: str
    source: str | None
    fans: int
    points_per_payer: int
    patterns: tuple[str, ...]
    deltas: dict[str, int]


@dataclass(frozen=True)
class EndSettlement:
    flower_pigs: tuple[str, ...]
    ready_players: tuple[str, ...]
    not_ready_players: tuple[str, ...]
    deltas: dict[str, int]


class SettlementEngine:
    def __init__(self, rules: ScoringRules | None = None):
        self.rules = rules or ScoringRules()

    def hand_fans(
        self,
        concealed_tiles: list[int],
        meld_tiles: Iterable[int],
        *,
        open_melds: int,
        dingque: str | None,
        self_draw: bool = False,
        kong_after_draw: bool = False,
    ) -> tuple[int, PatternResult]:
        result = recognize_patterns(
            concealed_tiles,
            meld_tiles,
            open_melds=open_melds,
            dingque=dingque,
        )
        fans = sum(self.rules.pattern_fans.get(pattern, 0) for pattern in result.patterns)
        fans += result.roots
        if self_draw:
            fans += self.rules.self_draw_fan
        if kong_after_draw:
            fans += self.rules.kong_after_draw_fan
        return min(self.rules.fan_cap, fans), result

    def settle_win(
        self,
        state: GameState,
        winner: str,
        concealed_tiles: list[int],
        *,
        source: str | None = None,
        winning_tile: int | None = None,
        kong_after_draw: bool = False,
    ) -> WinSettlement:
        player = state.players[winner]
        completed = concealed_tiles.copy()
        expected_before_claim = 13 - 3 * player.open_meld_count
        if winning_tile is not None and len(completed) == expected_before_claim:
            completed.append(winning_tile)
        meld_tiles = [meld.tile for meld in player.melds for _ in range(meld.size)]
        fans, patterns = self.hand_fans(
            completed,
            meld_tiles,
            open_melds=player.open_meld_count,
            dingque=player.dingque,
            self_draw=source is None,
            kong_after_draw=kong_after_draw,
        )
        points = self.rules.base_points * (2 ** fans)
        deltas = {seat: 0 for seat in state.players}
        if source is None:
            payers = [
                seat for seat, other in state.players.items()
                if seat != winner and other.active
            ]
        else:
            payers = [source]
        for payer in payers:
            deltas[payer] -= points
            deltas[winner] += points
        return WinSettlement(
            winner=winner,
            source=source,
            fans=fans,
            points_per_payer=points,
            patterns=patterns.patterns,
            deltas=deltas,
        )

    def settle_gang(
        self,
        state: GameState,
        player: str,
        kind: str,
        *,
        source: str | None = None,
    ) -> dict[str, int]:
        deltas = {seat: 0 for seat in state.players}
        if kind == "an":
            amount = self.rules.concealed_gang_payment * self.rules.base_points
            payers = [seat for seat, other in state.players.items() if seat != player and other.active]
        elif kind == "ming":
            if source is None:
                raise ValueError("明杠必须有来源玩家")
            amount = self.rules.exposed_gang_payment * self.rules.base_points
            payers = [source]
        elif kind == "add":
            amount = self.rules.added_gang_payment * self.rules.base_points
            payers = [seat for seat, other in state.players.items() if seat != player and other.active]
        else:
            raise ValueError("杠类型必须是 an、ming 或 add")
        for payer in payers:
            deltas[payer] -= amount
            deltas[player] += amount
        return deltas

    def settle_end(
        self,
        state: GameState,
        hands: dict[str, list[int]],
    ) -> EndSettlement:
        deltas = {seat: 0 for seat in state.players}
        flower_pigs = tuple(
            seat
            for seat, hand in hands.items()
            if state.players[seat].dingque
            and any(tile_suit(tile) == state.players[seat].dingque for tile in hand)
            and not state.players[seat].won
        )
        flower_amount = self.rules.base_points * (2 ** self.rules.flower_pig_fan)
        winners = [seat for seat, player in state.players.items() if player.won]
        for pig in flower_pigs:
            for winner in winners:
                deltas[pig] -= flower_amount
                deltas[winner] += flower_amount

        ready_players: list[str] = []
        not_ready_players: list[str] = []
        if self.rules.ready_penalty_enabled:
            for seat, hand in hands.items():
                player = state.players[seat]
                if player.won or seat in flower_pigs:
                    continue
                distance = steps_to_ready(hand, player.open_meld_count)
                if distance == 0 and effective_tiles(
                    hand,
                    player.open_meld_count,
                    dingque=player.dingque,
                ):
                    ready_players.append(seat)
                else:
                    not_ready_players.append(seat)
            amount = self.rules.base_points
            for payer in not_ready_players:
                for ready in ready_players:
                    deltas[payer] -= amount
                    deltas[ready] += amount

        return EndSettlement(
            flower_pigs=flower_pigs,
            ready_players=tuple(ready_players),
            not_ready_players=tuple(not_ready_players),
            deltas=deltas,
        )

    @staticmethod
    def apply_deltas(scores: Counter[str], deltas: dict[str, int]) -> None:
        for seat, amount in deltas.items():
            scores[seat] += amount
