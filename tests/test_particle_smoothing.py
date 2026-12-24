import pytest

from chuanmahjong.particle_smoothing import (
    sample_ancestor_trajectories,
    sample_ffbsi_trajectories,
    smoothed_tile_count_distribution,
)
from chuanmahjong.session import GameSession
from chuanmahjong.tiles import parse_tile, parse_tiles


def recorded_session():
    session = GameSession(
        parse_tiles("123456m258p34679s"),
        dealer="self",
        player_count=3,
        particles=100,
        max_particles=300,
        seed=120,
        record_history=True,
    )
    session.record({"type": "dingque", "player": "self", "suit": "p"})
    session.record({"type": "dingque", "player": "right", "suit": "m"})
    session.record({"type": "dingque", "player": "left", "suit": "s"})
    session.record({"type": "discard", "player": "self", "tile": parse_tile("8p")})
    session.record({"type": "draw", "player": "right", "tile": None})
    session.record({"type": "discard", "player": "right", "tile": parse_tile("1m")})
    return session


def test_particle_history_and_ancestor_smoothing():
    session = recorded_session()
    frames = session.inference.history_frames
    assert len(frames) >= 4
    trajectories = sample_ancestor_trajectories(frames, samples=20, seed=121)
    assert len(trajectories) == 20
    assert all(len(trajectory.particles) == len(frames) for trajectory in trajectories)
    distribution = smoothed_tile_count_distribution(
        trajectories, "right", parse_tile("5p"), time=0
    )
    assert sum(distribution.values()) == pytest.approx(1.0)


def test_ffbsi_style_backward_simulation_returns_normalized_samples():
    frames = recorded_session().inference.history_frames
    trajectories = sample_ffbsi_trajectories(frames, samples=10, seed=122)
    assert len(trajectories) == 10
    assert all(len(trajectory.particles) == len(frames) for trajectory in trajectories)
