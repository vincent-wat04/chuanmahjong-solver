"""Deterministic three- or four-player Sichuan Mahjong simulator."""

from __future__ import annotations

import random
from collections import Counter

from ..hand import is_win
from ..rules import GameState, seats_for
from ..layout_model import LayoutPosteriorModel
from ..settlement import ScoringRules, SettlementEngine
from ..tiles import tile_suit
from .model import Agent, AgentView, GameResult, GameTrace, PublicPlayerView


class GameSimulator:
    def __init__(
        self,
        agents: dict[str, Agent],
        *,
        player_count: int = 4,
        dealer: str = "self",
        observer: str = "self",
        seed: int = 0,
        max_events: int = 600,
        scoring_rules: ScoringRules | None = None,
    ):
        self.seats = seats_for(player_count)
        if set(agents) != set(self.seats):
            raise ValueError(f"Agent 座位必须恰好是 {self.seats}")
        if dealer not in self.seats or observer not in self.seats:
            raise ValueError("庄家和观察者必须是本局座位")
        if observer != "self":
            raise ValueError("当前模拟器使用 self 作为 solver 观察座位")
        self.agents = agents
        self.player_count = player_count
        self.dealer = dealer
        self.observer = observer
        self.seed = seed
        self.random = random.Random(seed)
        self.max_events = max_events
        self.settlement = SettlementEngine(scoring_rules)
        self.scores: Counter[str] = Counter()
        self.hands: dict[str, list[int]] = {}
        self.physical_rows: dict[str, list[int]] = {}
        self.wall: list[int] = []
        self.state: GameState
        self.trace = GameTrace(observer=observer)
        self.deal_ins: Counter[str] = Counter()
        self.self_draw_winners: list[str] = []

    def play(self) -> GameResult:
        self._deal()
        self._declare_dingque()
        current = self.dealer
        needs_draw = False  # Dealer starts with fourteen tiles.

        while self.wall and self._unfinished_players() > 1 and len(self.trace.observed) < self.max_events:
            if not self.state.players[current].active:
                current = self._next_active(current)
                needs_draw = True
                continue

            if needs_draw:
                if not self._draw(current):
                    break
                if self._may_self_hu(current):
                    current = self._next_active(current)
                    needs_draw = True
                    continue

            self_hu_after_gang = self._handle_concealed_gangs(current)
            if self_hu_after_gang:
                current = self._next_active(current)
                needs_draw = True
                continue

            tile = self.agents[current].choose_discard(self._view(current, self._discard_actions(current)))
            if tile not in self._legal_discards(current):
                raise ValueError(f"Agent {current} 选择了非法弃牌 {tile}")
            slot = self._remove_from_row(current, tile)
            self.hands[current].remove(tile)
            self._record({"type": "discard", "player": current, "tile": tile, "slot": slot})
            next_player, needs_draw = self._resolve_discard(current, tile)
            if next_player is None:
                break
            current = next_player

        end_settlement = self.settlement.settle_end(self.state, self.hands)
        self.settlement.apply_deltas(self.scores, end_settlement.deltas)
        remaining = tuple(seat for seat in self.seats if not self.state.players[seat].won)
        return GameResult(
            seed=self.seed,
            player_count=self.player_count,
            winners=tuple(self.state.winners),
            remaining_players=remaining,
            wall_remaining=len(self.wall),
            events=len(self.trace.observed),
            trace=self.trace,
            deal_ins=tuple(sorted(self.deal_ins.items())),
            self_draw_winners=tuple(self.self_draw_winners),
            net_scores=tuple((seat, self.scores[seat]) for seat in self.seats),
        )

    def _deal(self) -> None:
        deck = [tile for tile in range(27) for _ in range(4)]
        self.random.shuffle(deck)
        self.hands = {}
        for seat in self.seats:
            count = 14 if seat == self.dealer else 13
            self.hands[seat] = sorted(deck[-count:])
            del deck[-count:]
        self.physical_rows = {
            seat: self._arranged_row(self.hands[seat], self.agents[seat])
            for seat in self.seats
        }
        self.wall = deck
        self.deal_ins = Counter()
        self.self_draw_winners = []
        self.scores = Counter({seat: 0 for seat in self.seats})
        self.state = GameState.new(
            self.hands["self"].copy(),
            dealer=self.dealer,
            player_count=self.player_count,
        )
        self.trace = GameTrace(
            observer=self.observer,
            player_count=self.player_count,
            dealer=self.dealer,
            initial_hand=tuple(sorted(self.hands[self.observer])),
        )
        for seat, agent in self.agents.items():
            start_game = getattr(agent, "start_game", None)
            if start_game is not None:
                start_game(
                    seat=seat,
                    hand=tuple(sorted(self.hands[seat])),
                    dealer=self.dealer,
                    player_count=self.player_count,
                )

    def _declare_dingque(self) -> None:
        for seat in self.seats:
            suit = self.agents[seat].choose_dingque(self._view(seat))
            if suit not in "mps":
                raise ValueError(f"Agent {seat} 返回非法定缺 {suit!r}")
            self._record({"type": "dingque", "player": seat, "suit": suit})

    def _view(self, seat: str, legal_actions: tuple[str, ...] = ()) -> AgentView:
        players = tuple(
            PublicPlayerView(
                seat=other,
                concealed_count=self.state.players[other].concealed_count,
                dingque=self.state.players[other].dingque,
                melds=tuple(
                    (meld.kind, meld.tile, meld.source)
                    for meld in self.state.players[other].melds
                ),
                discards=tuple(discard.tile for discard in self.state.players[other].discards),
                active=self.state.players[other].active,
                won=self.state.players[other].won,
            )
            for other in self.seats
        )
        return AgentView(
            seat=seat,
            hand=tuple(sorted(self.hands[seat])),
            player_count=self.player_count,
            dealer=self.dealer,
            wall_remaining=len(self.wall),
            players=players,
            last_discard=self.state.last_discard,
            legal_actions=legal_actions,
        )

    def _record(self, event: dict) -> None:
        state_event = dict(event)
        observed_event = dict(event)
        if event["type"] == "draw" and event["player"] != self.observer:
            state_event["tile"] = None
            observed_event["tile"] = None
        self.state.apply(state_event)
        if self.state.wall_remaining != len(self.wall):
            raise AssertionError("模拟牌墙与公开状态不一致")
        self.trace.append(observed_event, self.hands, self.wall, self.agents)
        for seat, agent in self.agents.items():
            observe_event = getattr(agent, "observe_event", None)
            if observe_event is None:
                continue
            perspective_event = dict(event)
            if event["type"] == "draw" and event["player"] != seat:
                perspective_event["tile"] = None
            observe_event(perspective_event)

    def _draw(self, seat: str) -> bool:
        if not self.wall:
            return False
        tile = self.wall.pop()
        gap = self._insert_into_row(seat, tile)
        self.hands[seat].append(tile)
        self.hands[seat].sort()
        self._record({"type": "draw", "player": seat, "tile": tile, "insert": f"g{gap}"})
        return True

    def _may_self_hu(self, seat: str) -> bool:
        player = self.state.players[seat]
        if not is_win(self.hands[seat], player.open_meld_count, player.dingque):
            return False
        if not self.agents[seat].choose_self_hu(self._view(seat, ("hu", "pass"))):
            return False
        settlement = self.settlement.settle_win(
            self.state,
            seat,
            self.hands[seat],
            source=None,
        )
        self.settlement.apply_deltas(self.scores, settlement.deltas)
        self._record({"type": "hu", "player": seat})
        self.self_draw_winners.append(seat)
        return True

    def _handle_concealed_gangs(self, seat: str) -> bool:
        while self.state.players[seat].active:
            player = self.state.players[seat]
            counts = Counter(self.hands[seat])
            candidates = tuple(
                tile
                for tile, count in counts.items()
                if count == 4 and (not player.dingque or tile_suit(tile) != player.dingque)
            )
            if not candidates:
                return False
            chosen = self.agents[seat].choose_concealed_gang(
                self._view(seat, tuple(f"gang:{tile}" for tile in candidates) + ("pass",)),
                candidates,
            )
            if chosen is None:
                return False
            if chosen not in candidates:
                raise ValueError(f"Agent {seat} 选择了非法暗杠")
            for _ in range(4):
                self.hands[seat].remove(chosen)
                self._remove_from_row(seat, chosen)
            self._record({"type": "gang", "player": seat, "tile": chosen, "kind": "an"})
            self.settlement.apply_deltas(
                self.scores,
                self.settlement.settle_gang(self.state, seat, "an"),
            )
            if not self._draw(seat):
                return False
            if self._may_self_hu(seat):
                return True
        return False

    def _resolve_discard(self, source: str, tile: int) -> tuple[str | None, bool]:
        responders = [seat for seat in self._ordered_after(source) if self.state.players[seat].active]
        decisions: dict[str, str] = {}
        winners: list[str] = []
        for seat in responders:
            legal = self._response_actions(seat, tile)
            decision = self.agents[seat].choose_response(self._view(seat, legal), tile, source, legal)
            if decision not in legal:
                raise ValueError(f"Agent {seat} 返回非法响应 {decision!r}")
            decisions[seat] = decision
            if "hu" in legal and decision != "hu":
                self._record({"type": "pass_hu", "player": seat, "tile": tile})
            if decision == "hu":
                winners.append(seat)

        if winners:
            self.deal_ins[source] += len(winners)
            for winner in winners:
                settlement = self.settlement.settle_win(
                    self.state,
                    winner,
                    self.hands[winner],
                    source=source,
                    winning_tile=tile,
                )
                self.settlement.apply_deltas(self.scores, settlement.deltas)
                self._record({"type": "hu", "player": winner, "tile": tile})
            if self._unfinished_players() <= 1:
                return None, True
            return self._next_active(source), True

        for seat in responders:
            decision = decisions[seat]
            if decision == "gang":
                for _ in range(3):
                    self.hands[seat].remove(tile)
                    self._remove_from_row(seat, tile)
                self._record(
                    {"type": "gang", "player": seat, "tile": tile, "kind": "ming", "source": source}
                )
                self.settlement.apply_deltas(
                    self.scores,
                    self.settlement.settle_gang(self.state, seat, "ming", source=source),
                )
                return seat, True
            if decision == "peng":
                for _ in range(2):
                    self.hands[seat].remove(tile)
                    self._remove_from_row(seat, tile)
                self._record({"type": "peng", "player": seat, "tile": tile, "source": source})
                return seat, False
        return self._next_active(source), True

    def _response_actions(self, seat: str, tile: int) -> tuple[str, ...]:
        player = self.state.players[seat]
        actions = ["pass"]
        if is_win(self.hands[seat] + [tile], player.open_meld_count, player.dingque):
            actions.append("hu")
        if not player.dingque or tile_suit(tile) != player.dingque:
            count = self.hands[seat].count(tile)
            if count >= 2:
                actions.append("peng")
            if count >= 3:
                actions.append("gang")
        return tuple(actions)

    def _legal_discards(self, seat: str) -> tuple[int, ...]:
        hand = self.hands[seat]
        dingque = self.state.players[seat].dingque
        if dingque:
            forced = sorted({tile for tile in hand if tile_suit(tile) == dingque})
            if forced:
                return tuple(forced)
        return tuple(sorted(set(hand)))

    def _discard_actions(self, seat: str) -> tuple[str, ...]:
        return tuple(f"discard:{tile}" for tile in self._legal_discards(seat))

    def _arranged_row(self, hand: list[int], agent: Agent) -> list[int]:
        hypothesis = getattr(agent, "layout_hypothesis", lambda: "random")()
        if hypothesis == "random":
            row = hand.copy()
            self.random.shuffle(row)
            return row
        return LayoutPosteriorModel._ordered(hand.copy(), hypothesis)

    def _insert_into_row(self, seat: str, tile: int) -> int:
        row = self.physical_rows[seat]
        hypothesis = getattr(self.agents[seat], "layout_hypothesis", lambda: "random")()
        if hypothesis == "random":
            gap = self.random.randrange(len(row) + 1)
            row.insert(gap, tile)
            return gap
        ordered = LayoutPosteriorModel._ordered(row + [tile], hypothesis)
        possible = [index for index, value in enumerate(ordered) if value == tile]
        gap = possible[len(possible) // 2]
        self.physical_rows[seat] = ordered
        return gap

    def _remove_from_row(self, seat: str, tile: int) -> int:
        row = self.physical_rows[seat]
        positions = [index for index, value in enumerate(row) if value == tile]
        if not positions:
            raise AssertionError("物理手牌位置与真实手牌不一致")
        index = positions[0]
        row.pop(index)
        return index + 1

    def _ordered_after(self, seat: str) -> list[str]:
        index = self.seats.index(seat)
        return [self.seats[(index + offset) % len(self.seats)] for offset in range(1, len(self.seats))]

    def _next_active(self, seat: str) -> str:
        for candidate in self._ordered_after(seat):
            if self.state.players[candidate].active:
                return candidate
        return seat

    def _unfinished_players(self) -> int:
        return sum(not player.won for player in self.state.players.values())
