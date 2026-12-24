"""Information-safe simulation views and replay traces."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol, Sequence

from ..rules import Meld


@dataclass(frozen=True)
class PublicPlayerView:
    seat: str
    concealed_count: int
    dingque: str | None
    melds: tuple[tuple[str, int, str | None], ...]
    discards: tuple[int, ...]
    active: bool
    won: bool


@dataclass(frozen=True)
class AgentView:
    """Everything one simulated player may legally use for a decision."""

    seat: str
    hand: tuple[int, ...]
    player_count: int
    dealer: str
    wall_remaining: int
    players: tuple[PublicPlayerView, ...]
    last_discard: tuple[str, int] | None
    legal_actions: tuple[str, ...] = ()

    @property
    def own(self) -> PublicPlayerView:
        return next(player for player in self.players if player.seat == self.seat)


class Agent(Protocol):
    def choose_dingque(self, view: AgentView) -> str: ...

    def choose_discard(self, view: AgentView) -> int: ...

    def choose_response(
        self,
        view: AgentView,
        tile: int,
        source: str,
        legal_actions: tuple[str, ...],
    ) -> str: ...

    def choose_concealed_gang(self, view: AgentView, candidates: tuple[int, ...]) -> int | None: ...

    def choose_self_hu(self, view: AgentView) -> bool: ...

    def strategy_label(self) -> str: ...


@dataclass(frozen=True)
class ObservedEvent:
    index: int
    event: dict[str, Any]


@dataclass(frozen=True)
class GroundTruthFrame:
    index: int
    hands: dict[str, tuple[int, ...]]
    wall: tuple[int, ...]
    strategies: dict[str, str]


@dataclass
class GameTrace:
    observer: str
    player_count: int = 4
    dealer: str = "self"
    initial_hand: tuple[int, ...] = ()
    observed: list[ObservedEvent] = field(default_factory=list)
    truth: list[GroundTruthFrame] = field(default_factory=list)

    def append(
        self,
        event: dict[str, Any],
        hands: dict[str, list[int]],
        wall: list[int],
        agents: dict[str, Agent],
    ) -> None:
        index = len(self.observed)
        self.observed.append(ObservedEvent(index=index, event=dict(event)))
        self.truth.append(
            GroundTruthFrame(
                index=index,
                hands={seat: tuple(sorted(hand)) for seat, hand in hands.items()},
                wall=tuple(wall),
                strategies={seat: agent.strategy_label() for seat, agent in agents.items()},
            )
        )


@dataclass(frozen=True)
class GameResult:
    seed: int
    player_count: int
    winners: tuple[str, ...]
    remaining_players: tuple[str, ...]
    wall_remaining: int
    events: int
    trace: GameTrace
    deal_ins: tuple[tuple[str, int], ...] = ()
    self_draw_winners: tuple[str, ...] = ()
    net_scores: tuple[tuple[str, int], ...] = ()
