"""Simulation agents with strict information-set inputs."""

from __future__ import annotations

import random

from ..tiles import tile_suit
from .model import AgentView


class BaseAgent:
    """Safe defaults: accept wins, skip optional gangs, and pass other calls."""

    def choose_dingque(self, view: AgentView) -> str:
        counts = {suit: sum(tile_suit(tile) == suit for tile in view.hand) for suit in "mps"}
        return min(counts, key=lambda suit: (counts[suit], suit))

    def choose_discard(self, view: AgentView) -> int:
        raise NotImplementedError

    def choose_response(
        self,
        view: AgentView,
        tile: int,
        source: str,
        legal_actions: tuple[str, ...],
    ) -> str:
        return "hu" if "hu" in legal_actions else "pass"

    def choose_concealed_gang(self, view: AgentView, candidates: tuple[int, ...]) -> int | None:
        return None

    def choose_self_hu(self, view: AgentView) -> bool:
        return True

    def strategy_label(self) -> str:
        return "flexible"


class RandomLegalAgent(BaseAgent):
    """Uniform legal baseline used to validate rules and information isolation."""

    def __init__(self, seed: int = 0, call_probability: float = 0.35):
        self.random = random.Random(seed)
        self.call_probability = call_probability

    def choose_dingque(self, view: AgentView) -> str:
        return self.random.choice(tuple("mps"))

    def choose_discard(self, view: AgentView) -> int:
        legal_tiles = [int(action.split(":", 1)[1]) for action in view.legal_actions if action.startswith("discard:")]
        if not legal_tiles:
            raise ValueError("没有合法弃牌")
        return self.random.choice(legal_tiles)

    def choose_response(
        self,
        view: AgentView,
        tile: int,
        source: str,
        legal_actions: tuple[str, ...],
    ) -> str:
        if "hu" in legal_actions:
            return "hu"
        calls = [action for action in legal_actions if action != "pass"]
        if calls and self.random.random() < self.call_probability:
            return self.random.choice(calls)
        return "pass"

    def choose_concealed_gang(self, view: AgentView, candidates: tuple[int, ...]) -> int | None:
        if candidates and self.random.random() < self.call_probability / 2:
            return self.random.choice(candidates)
        return None

    def strategy_label(self) -> str:
        return "random"
