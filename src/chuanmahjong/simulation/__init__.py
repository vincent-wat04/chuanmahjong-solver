"""Simulation and evaluation support for the Sichuan Mahjong solver."""

from .agents import BaseAgent, RandomLegalAgent
from .game import GameSimulator
from .model import AgentView, GameResult, GameTrace

__all__ = [
    "AgentView",
    "BaseAgent",
    "GameResult",
    "GameSimulator",
    "GameTrace",
    "RandomLegalAgent",
]
