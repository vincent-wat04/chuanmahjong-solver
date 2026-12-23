"""Simulation and evaluation support for the Sichuan Mahjong solver."""

from .agents import (
    BaseAgent,
    BayesianSolverAgent,
    EfficiencyAgent,
    LookaheadAgent,
    RandomLegalAgent,
    RouteMixtureAgent,
)
from .evaluation import (
    ActionPredictionMetrics,
    HiddenHandMetrics,
    RouteMetrics,
    TournamentRunner,
    TournamentSummary,
    binary_log_loss,
    brier_score,
    calibration_curve,
    evaluate_action_predictions,
    evaluate_hidden_hand_posterior,
    evaluate_route_posterior,
)
from .game import GameSimulator
from .model import AgentView, GameResult, GameTrace

__all__ = [
    "AgentView",
    "ActionPredictionMetrics",
    "BaseAgent",
    "BayesianSolverAgent",
    "EfficiencyAgent",
    "GameResult",
    "GameSimulator",
    "GameTrace",
    "HiddenHandMetrics",
    "LookaheadAgent",
    "RandomLegalAgent",
    "RouteMixtureAgent",
    "RouteMetrics",
    "TournamentRunner",
    "TournamentSummary",
    "binary_log_loss",
    "brier_score",
    "calibration_curve",
    "evaluate_action_predictions",
    "evaluate_hidden_hand_posterior",
    "evaluate_route_posterior",
]
