"""Offline ancestor and FFBSi-style smoothing for recorded particle histories."""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import Callable, Sequence

from .inference import Particle, ParticleHistoryFrame


@dataclass(frozen=True)
class ParticleTrajectory:
    particles: tuple[Particle, ...]


TransitionScore = Callable[[Particle, Particle], float]


def sample_ancestor_trajectories(
    frames: Sequence[ParticleHistoryFrame],
    *,
    samples: int = 100,
    seed: int = 0,
) -> list[ParticleTrajectory]:
    if not frames:
        return []
    rng = random.Random(seed)
    final = frames[-1]
    final_weights = [particle.weight for particle in final.particles]
    trajectories: list[ParticleTrajectory] = []
    for _ in range(samples):
        index = rng.choices(range(len(final.particles)), weights=final_weights, k=1)[0]
        path = [final.particles[index]]
        for time in range(len(frames) - 1, 0, -1):
            ancestors = frames[time].ancestors
            if index >= len(ancestors):
                raise ValueError("粒子祖先索引与历史帧不一致")
            index = ancestors[index]
            path.append(frames[time - 1].particles[index])
        trajectories.append(ParticleTrajectory(tuple(reversed(path))))
    return trajectories


def sample_ffbsi_trajectories(
    frames: Sequence[ParticleHistoryFrame],
    *,
    samples: int = 100,
    seed: int = 0,
    transition_score: TransitionScore | None = None,
) -> list[ParticleTrajectory]:
    """Backward-simulation smoother using filtered weights and transition compatibility."""
    if not frames:
        return []
    rng = random.Random(seed)
    scorer = transition_score or _default_transition_score
    final = frames[-1]
    final_weights = [particle.weight for particle in final.particles]
    trajectories: list[ParticleTrajectory] = []
    for _ in range(samples):
        following_index = rng.choices(
            range(len(final.particles)), weights=final_weights, k=1
        )[0]
        following = final.particles[following_index]
        path = [following]
        for time in range(len(frames) - 2, -1, -1):
            frame = frames[time]
            log_weights = []
            for particle in frame.particles:
                log_weights.append(
                    math.log(max(1e-300, particle.weight))
                    + scorer(particle, following)
                )
            peak = max(log_weights)
            weights = [math.exp(max(-700.0, value - peak)) for value in log_weights]
            index = rng.choices(range(len(frame.particles)), weights=weights, k=1)[0]
            following = frame.particles[index]
            path.append(following)
        trajectories.append(ParticleTrajectory(tuple(reversed(path))))
    return trajectories


def smoothed_tile_count_distribution(
    trajectories: Sequence[ParticleTrajectory],
    seat: str,
    tile: int,
    time: int,
) -> dict[int, float]:
    if not trajectories:
        return {}
    counts = {amount: 0 for amount in range(5)}
    for trajectory in trajectories:
        amount = trajectory.particles[time].hands[seat].count(tile)
        counts[amount] += 1
    return {
        amount: count / len(trajectories)
        for amount, count in counts.items()
        if count
    }


def _default_transition_score(previous: Particle, following: Particle) -> float:
    """Approximate local transition density from concealed-tile edit distance."""
    distance = 0
    shared_seats = set(previous.hands) & set(following.hands)
    for seat in shared_seats:
        before = [0] * 27
        after = [0] * 27
        for tile in previous.hands[seat]:
            before[tile] += 1
        for tile in following.hands[seat]:
            after[tile] += 1
        distance += sum(abs(left - right) for left, right in zip(before, after))
    return -0.75 * distance
