"""Event-sourced game session with deterministic rebuild and persistence."""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

from .inference import InferenceDegenerated, ParticleFilter
from .rules import GameState


class GameSession:
    def __init__(
        self,
        own_hand: list[int],
        dealer: str = "self",
        *,
        player_count: int = 4,
        particles: int = 1500,
        max_particles: int | None = None,
        seed: int = 0,
        record_history: bool = False,
        position_mode: str = "none",
    ):
        self.initial_hand = own_hand.copy()
        self.dealer = dealer
        self.player_count = player_count
        self.particle_count = particles
        self.max_particles = max_particles or min(12_000, particles * 4)
        self.seed = seed
        self.record_history = record_history
        self.position_mode = position_mode
        self.events: list[dict[str, Any]] = []
        self.state = GameState.new(self.initial_hand, dealer, player_count)
        self.inference = ParticleFilter(
            self.state,
            particles,
            seed,
            max_size=self.max_particles,
            record_history=self.record_history,
            position_mode=self.position_mode,
        )
        self.last_warning: str | None = None

    def record(self, event: dict[str, Any]) -> None:
        next_state = copy.deepcopy(self.state)
        next_state.apply(event)  # validate before changing the live session
        self.last_warning = None
        try:
            self.inference.observe(event, self.state, next_state)
        except InferenceDegenerated:
            self.inference.reset_from_state(
                next_state,
                target_size=min(self.max_particles, max(self.particle_count, len(self.inference.particles) * 2)),
                event=event,
            )
            self.last_warning = "历史粒子全部冲突，已按当前确定信息条件重建；早期软行为权重已丢失。"
        except Exception:
            self.inference.reset_from_state(self.state)
            raise
        self.state = next_state
        self.events.append(copy.deepcopy(event))

    def undo(self) -> dict[str, Any]:
        if not self.events:
            raise ValueError("没有可撤销的事件")
        removed = self.events.pop()
        events = copy.deepcopy(self.events)
        self._rebuild(events)
        return removed

    def _rebuild(self, events: list[dict[str, Any]]) -> None:
        self.state = GameState.new(self.initial_hand, self.dealer, self.player_count)
        self.inference = ParticleFilter(
            self.state,
            self.particle_count,
            self.seed,
            max_size=self.max_particles,
            record_history=self.record_history,
            position_mode=self.position_mode,
        )
        self.events = []
        for event in events:
            self.record(event)

    def save(self, path: str | Path) -> None:
        data = {
            "version": 4,
            "initial_hand": self.initial_hand,
            "dealer": self.dealer,
            "player_count": self.player_count,
            "particles": self.particle_count,
            "max_particles": self.max_particles,
            "seed": self.seed,
            "position_mode": self.position_mode,
            "events": self.events,
        }
        Path(path).write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "GameSession":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        session = cls(
            data["initial_hand"],
            data["dealer"],
            player_count=data.get("player_count", 4),
            particles=data.get("particles", 1500),
            max_particles=data.get("max_particles"),
            seed=data.get("seed", 0),
            position_mode=data.get("position_mode", "weak"),
        )
        for event in data.get("events", []):
            session.record(event)
        return session
