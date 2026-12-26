"""Deterministic public game state and event validation."""

from __future__ import annotations

from collections import Counter
from dataclasses import asdict, dataclass, field
from typing import Any

from .hand import is_win
from .tiles import SUITS, format_tile, tile_suit, to_counts

FOUR_PLAYER_SEATS = ("self", "right", "opposite", "left")
THREE_PLAYER_SEATS = ("self", "right", "left")
SEATS = FOUR_PLAYER_SEATS  # Backward-compatible four-player constant.


def seats_for(player_count: int) -> tuple[str, ...]:
    if player_count == 3:
        return THREE_PLAYER_SEATS
    if player_count == 4:
        return FOUR_PLAYER_SEATS
    raise ValueError("玩家人数必须是 3 或 4")


@dataclass
class Meld:
    kind: str  # peng, ming_gang, an_gang, add_gang
    tile: int
    source: str | None = None

    @property
    def size(self) -> int:
        return 3 if self.kind == "peng" else 4


@dataclass
class Discard:
    tile: int
    slot: int | None = None
    claimed_by: str | None = None


@dataclass
class PlayerState:
    seat: str
    concealed_count: int
    hand: list[int] | None = None
    dingque: str | None = None
    melds: list[Meld] = field(default_factory=list)
    discards: list[Discard] = field(default_factory=list)
    active: bool = True
    won: bool = False
    cleared_dingque_event: int | None = None

    @property
    def open_meld_count(self) -> int:
        return len(self.melds)


@dataclass
class GameState:
    players: dict[str, PlayerState]
    dealer: str
    player_count: int = 4
    revealed_counts: list[int] = field(default_factory=lambda: [0] * 27)
    wall_remaining: int = 55
    last_discard: tuple[str, int] | None = None
    event_number: int = 0
    winners: list[str] = field(default_factory=list)
    passed_hu: set[str] = field(default_factory=set)

    @classmethod
    def new(
        cls,
        own_hand: list[int],
        dealer: str = "self",
        player_count: int = 4,
    ) -> "GameState":
        seats = seats_for(player_count)
        if dealer not in seats:
            raise ValueError(f"{player_count} 人模式的庄家必须是：{', '.join(seats)}")
        to_counts(own_hand)
        expected = 14 if dealer == "self" else 13
        if len(own_hand) != expected:
            raise ValueError(f"开局时己方应有 {expected} 张牌，实际为 {len(own_hand)} 张")

        players: dict[str, PlayerState] = {}
        for seat in seats:
            count = 14 if seat == dealer else 13
            players[seat] = PlayerState(
                seat=seat,
                concealed_count=len(own_hand) if seat == "self" else count,
                hand=sorted(own_hand) if seat == "self" else None,
            )
        dealt = sum(player.concealed_count for player in players.values())
        return cls(
            players=players,
            dealer=dealer,
            player_count=player_count,
            wall_remaining=108 - dealt,
        )

    @property
    def seats(self) -> tuple[str, ...]:
        return tuple(self.players)

    @property
    def own(self) -> PlayerState:
        return self.players["self"]

    def visible_counts(self) -> list[int]:
        counts = self.revealed_counts.copy()
        if self.own.hand:
            for tile in self.own.hand:
                counts[tile] += 1
        return counts

    def unknown_counts(self) -> list[int]:
        return [4 - count for count in self.visible_counts()]

    def apply(self, event: dict[str, Any]) -> None:
        kind = event.get("type")
        if kind == "dingque":
            self._dingque(event)
        elif kind == "draw":
            self._draw(event)
        elif kind == "discard":
            self._discard(event)
        elif kind == "peng":
            self._peng(event)
        elif kind == "gang":
            self._gang(event)
        elif kind == "hu":
            self._hu(event)
        elif kind == "pass_hu":
            self._pass_hu(event)
        else:
            raise ValueError(f"未知事件类型：{kind!r}")
        self.event_number += 1
        self._validate_tile_conservation()

    def _player(self, event: dict[str, Any]) -> PlayerState:
        seat = event.get("player")
        if seat not in self.players:
            raise ValueError(f"未知玩家：{seat!r}")
        player = self.players[seat]
        if not player.active and event.get("type") not in {"dingque"}:
            raise ValueError(f"{seat} 已胡牌退出")
        return player

    def _dingque(self, event: dict[str, Any]) -> None:
        player = self._player(event)
        suit = event.get("suit")
        if suit not in SUITS:
            raise ValueError("定缺必须是 m、p 或 s")
        player.dingque = suit

    def _draw(self, event: dict[str, Any]) -> None:
        player = self._player(event)
        if self.wall_remaining <= 0:
            raise ValueError("牌墙已经为空")
        tile = event.get("tile")
        if player.seat == "self":
            if tile is None:
                raise ValueError("己方摸牌必须输入牌面")
            player.hand.append(tile)
            player.hand.sort()
        player.concealed_count += 1
        self.wall_remaining -= 1
        self.last_discard = None
        self.passed_hu.clear()

    def _discard(self, event: dict[str, Any]) -> None:
        player = self._player(event)
        tile = event["tile"]
        if player.concealed_count <= 0:
            raise ValueError("暗牌数量不足")
        if player.seat == "self":
            assert player.hand is not None
            if tile not in player.hand:
                raise ValueError(f"己方没有 {format_tile(tile)}")
            if player.dingque:
                has_dingque = any(tile_suit(value) == player.dingque for value in player.hand)
                if has_dingque and tile_suit(tile) != player.dingque:
                    raise ValueError("手里仍有缺门牌，必须先打缺门")
            player.hand.remove(tile)
        if player.dingque and player.cleared_dingque_event is None:
            if player.seat == "self":
                cleared = not any(tile_suit(value) == player.dingque for value in player.hand)
            else:
                # A legal non-dingque discard proves the concealed hand had
                # already cleared the missing suit at this observation point.
                cleared = tile_suit(tile) != player.dingque
            if cleared:
                player.cleared_dingque_event = self.event_number
        player.concealed_count -= 1
        player.discards.append(Discard(tile=tile, slot=event.get("slot")))
        self.revealed_counts[tile] += 1
        self.passed_hu.clear()
        self.last_discard = (player.seat, tile)

    def _claim_last_discard(self, source: str, tile: int, actor: str) -> None:
        if self.last_discard != (source, tile):
            raise ValueError("碰杠牌必须与最近一张弃牌一致")
        discards = self.players[source].discards
        if not discards or discards[-1].tile != tile or discards[-1].claimed_by:
            raise ValueError("最近弃牌不可再被调用")
        discards[-1].claimed_by = actor

    def _consume_concealed(self, player: PlayerState, tile: int, amount: int) -> None:
        if player.seat == "self":
            assert player.hand is not None
            if player.hand.count(tile) < amount:
                raise ValueError(f"己方 {format_tile(tile)} 数量不足")
            for _ in range(amount):
                player.hand.remove(tile)
        if player.concealed_count < amount:
            raise ValueError("暗牌数量不足")
        player.concealed_count -= amount
        self.revealed_counts[tile] += amount

    def _peng(self, event: dict[str, Any]) -> None:
        player = self._player(event)
        tile = event["tile"]
        source = event["source"]
        if source == player.seat:
            raise ValueError("不能碰自己的牌")
        self._claim_last_discard(source, tile, player.seat)
        self._consume_concealed(player, tile, 2)
        player.melds.append(Meld("peng", tile, source))
        self.last_discard = None
        self.passed_hu.clear()

    def _gang(self, event: dict[str, Any]) -> None:
        player = self._player(event)
        tile = event["tile"]
        gang_kind = event.get("kind")
        if gang_kind == "ming":
            source = event["source"]
            self._claim_last_discard(source, tile, player.seat)
            self._consume_concealed(player, tile, 3)
            player.melds.append(Meld("ming_gang", tile, source))
        elif gang_kind == "an":
            self._consume_concealed(player, tile, 4)
            player.melds.append(Meld("an_gang", tile, None))
        elif gang_kind == "add":
            meld = next((item for item in player.melds if item.kind == "peng" and item.tile == tile), None)
            if meld is None:
                raise ValueError("加杠需要已有的碰")
            self._consume_concealed(player, tile, 1)
            meld.kind = "add_gang"
        else:
            raise ValueError("杠类型必须是 ming、an 或 add")
        self.last_discard = None
        self.passed_hu.clear()

    def _pass_hu(self, event: dict[str, Any]) -> None:
        player = self._player(event)
        if self.last_discard is None:
            raise ValueError("当前没有可以响应的弃牌")
        source, tile = self.last_discard
        if player.seat == source:
            raise ValueError("不能对自己的弃牌记录过胡")
        event_tile = event.get("tile")
        if event_tile is not None and event_tile != tile:
            raise ValueError("过胡牌必须与最近一张弃牌一致")
        marker = player.seat
        if marker in self.passed_hu:
            raise ValueError("该玩家已对这张牌记录过胡")
        self.passed_hu.add(marker)

    def _hu(self, event: dict[str, Any]) -> None:
        player = self._player(event)
        tile = event.get("tile")
        if player.seat == "self":
            assert player.hand is not None
            candidate = player.hand.copy()
            if tile is not None and len(candidate) == 13 - 3 * player.open_meld_count:
                candidate.append(tile)
            if not is_win(candidate, player.open_meld_count, player.dingque):
                raise ValueError("己方手牌不构成合法胡牌")
        player.active = False
        player.won = True
        self.winners.append(player.seat)
        if len(self.winners) >= self.player_count - 1:
            for other in self.players.values():
                other.active = False

    def _validate_tile_conservation(self) -> None:
        visible = self.visible_counts()
        for tile, count in enumerate(visible):
            if count > 4:
                raise ValueError(f"{format_tile(tile)} 已记录 {count} 张，超过四张")
        for player in self.players.values():
            if player.concealed_count < 0:
                raise ValueError(f"{player.seat} 暗牌数量为负数")
            if player.hand is not None and len(player.hand) != player.concealed_count:
                raise ValueError("己方手牌列表与数量不一致")

    def summary(self) -> dict[str, Any]:
        return {
            "player_count": self.player_count,
            "dealer": self.dealer,
            "wall_remaining": self.wall_remaining,
            "winners": self.winners.copy(),
            "players": {
                seat: {
                    "concealed_count": player.concealed_count,
                    "dingque": player.dingque,
                    "cleared_dingque_event": player.cleared_dingque_event,
                    "melds": [asdict(meld) for meld in player.melds],
                    "discards": [asdict(discard) for discard in player.discards],
                    "active": player.active,
                }
                for seat, player in self.players.items()
            },
        }
