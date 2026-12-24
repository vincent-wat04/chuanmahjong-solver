"""Offline forward-backward smoothing for latent opponent strategy modes."""

from __future__ import annotations

import math
from dataclasses import dataclass

from .hand import is_win
from .hmm import forward_backward
from .opponent_model import STRATEGY_MODES, StrategyPosteriorModel
from .session import GameSession
from .simulation.model import GameTrace


@dataclass(frozen=True)
class StrategySmoothingResult:
    event_indices: tuple[int, ...]
    true_labels: tuple[str, ...]
    filtered: tuple[dict[str, float], ...]
    smoothed: tuple[dict[str, float], ...]
    viterbi_path: tuple[str, ...]
    filtered_cross_entropy: float
    smoothed_cross_entropy: float


def smooth_strategy_trace(
    trace: GameTrace,
    target_seat: str,
    *,
    particles: int = 100,
    seed: int = 0,
    strategy_model: StrategyPosteriorModel | None = None,
    max_actions: int | None = None,
) -> StrategySmoothingResult:
    if target_seat == trace.observer:
        raise ValueError("离线策略平滑目标必须是对手")
    session = GameSession(
        list(trace.initial_hand),
        trace.dealer,
        player_count=trace.player_count,
        particles=particles,
        max_particles=particles * 3,
        seed=seed,
    )
    model = strategy_model or session.inference.strategy_model
    session.inference.strategy_model = model
    event_indices: list[int] = []
    labels: list[str] = []
    hand_priors: list[dict[str, float]] = []
    emission_maps: list[dict[str, float]] = []

    for observed, truth in zip(trace.observed, trace.truth, strict=True):
        event = observed.event
        if event.get("player") == target_seat and event["type"] in {
            "discard", "peng", "gang", "pass_hu", "hu"
        }:
            hand = _hand_before_event(list(truth.hands[target_seat]), event)
            hand_prior = model.initial(hand, session.state, target_seat)
            likelihoods = _event_likelihoods(
                session,
                hand,
                event,
                target_seat,
            )
            event_indices.append(observed.index)
            labels.append(truth.strategies.get(target_seat, "flexible"))
            hand_priors.append(hand_prior)
            emission_maps.append(likelihoods)
        session.record(event)
        if max_actions is not None and len(event_indices) >= max_actions:
            break

    if not event_indices:
        return StrategySmoothingResult((), (), (), (), (), 0.0, 0.0)

    initial = [hand_priors[0][mode] for mode in STRATEGY_MODES]
    transitions = []
    for time in range(1, len(event_indices)):
        reset = hand_priors[time]
        matrix = []
        for previous in STRATEGY_MODES:
            row = []
            for current in STRATEGY_MODES:
                value = (model.persistence if current == previous else 0.0)
                value += (1 - model.persistence) * reset[current]
                row.append(value)
            matrix.append(row)
        transitions.append(matrix)
    emissions = [
        [max(1e-12, values[mode]) for mode in STRATEGY_MODES]
        for values in emission_maps
    ]
    result = forward_backward(initial, transitions, emissions)
    filtered = tuple(
        {mode: row[index] for index, mode in enumerate(STRATEGY_MODES)}
        for row in result.filtered
    )
    smoothed = tuple(
        {mode: row[index] for index, mode in enumerate(STRATEGY_MODES)}
        for row in result.smoothed
    )
    viterbi_path = tuple(STRATEGY_MODES[index] for index in result.viterbi_path)
    valid = [index for index, label in enumerate(labels) if label in STRATEGY_MODES]

    def cross_entropy(probabilities):
        if not valid:
            return 0.0
        return -sum(
            math.log(max(1e-12, probabilities[index][labels[index]]))
            for index in valid
        ) / len(valid)

    return StrategySmoothingResult(
        event_indices=tuple(event_indices),
        true_labels=tuple(labels),
        filtered=filtered,
        smoothed=smoothed,
        viterbi_path=viterbi_path,
        filtered_cross_entropy=cross_entropy(filtered),
        smoothed_cross_entropy=cross_entropy(smoothed),
    )


def _hand_before_event(hand_after: list[int], event: dict) -> list[int]:
    hand = hand_after.copy()
    if event["type"] == "discard":
        hand.append(event["tile"])
    elif event["type"] == "peng":
        hand.extend([event["tile"]] * 2)
    elif event["type"] == "gang":
        amount = {"ming": 3, "an": 4, "add": 1}[event["kind"]]
        hand.extend([event["tile"]] * amount)
    return hand


def _event_likelihoods(
    session: GameSession,
    hand: list[int],
    event: dict,
    seat: str,
) -> dict[str, float]:
    model = session.inference.strategy_model
    if event["type"] == "discard":
        return session.inference.discard_mode_likelihoods(
            hand, event["tile"], session.state, seat
        )
    if event["type"] in {"peng", "gang"}:
        call = "peng" if event["type"] == "peng" else "gang"
        return model.call_likelihoods(tile=event["tile"], call=call)
    tile = event.get("tile")
    if tile is None and session.state.last_discard:
        tile = session.state.last_discard[1]
    can_win = bool(tile is not None) and is_win(
        hand + [tile],
        session.state.players[seat].open_meld_count,
        session.state.players[seat].dingque,
    )
    route_values = model.route_values(hand, session.state, seat)
    passes = model.pass_hu_likelihoods(
        can_win=can_win,
        future_value=max(route_values.values()),
        route_values=route_values,
    )
    if event["type"] == "pass_hu":
        return passes
    return {mode: max(1e-12, 1 - probability) for mode, probability in passes.items()}
