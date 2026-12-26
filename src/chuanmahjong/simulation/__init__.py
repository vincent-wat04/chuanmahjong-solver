"""Simulation and evaluation support for the Sichuan Mahjong solver."""

from .agents import (
    BaseAgent,
    BayesianSolverAgent,
    EfficiencyAgent,
    HybridSolverAgent,
    LookaheadAgent,
    RandomLegalAgent,
    RouteMixtureAgent,
)
from .evaluation import (
    ActionPredictionMetrics,
    HiddenHandMetrics,
    PositionAblationReport,
    RouteMetrics,
    StageAblationReport,
    TournamentRunner,
    TournamentSummary,
    binary_log_loss,
    brier_score,
    calibration_curve,
    evaluate_action_predictions,
    evaluate_hidden_hand_posterior,
    evaluate_position_ablation,
    evaluate_route_posterior,
    evaluate_stage_ablation,
)
from .game import GameSimulator
from .model import AgentView, GameResult, GameTrace
from .oracle import DecisionRegret, RegretReport, evaluate_oracle_regret

__all__ = [
    "AgentView",
    "ActionPredictionMetrics",
    "BaseAgent",
    "BayesianSolverAgent",
    "DecisionRegret",
    "EfficiencyAgent",
    "GameResult",
    "GameSimulator",
    "GameTrace",
    "HiddenHandMetrics",
    "HybridSolverAgent",
    "LookaheadAgent",
    "PositionAblationReport",
    "RandomLegalAgent",
    "RegretReport",
    "RouteMixtureAgent",
    "RouteMetrics",
    "StageAblationReport",
    "TournamentRunner",
    "TournamentSummary",
    "binary_log_loss",
    "brier_score",
    "calibration_curve",
    "evaluate_action_predictions",
    "evaluate_hidden_hand_posterior",
    "evaluate_oracle_regret",
    "evaluate_position_ablation",
    "evaluate_route_posterior",
    "evaluate_stage_ablation",
]
