import pytest

from chuanmahjong.cli import run_command
from chuanmahjong.inference import ParticleFilter
from chuanmahjong.rules import GameState
from chuanmahjong.strategy import StrategyEngine
from chuanmahjong.tiles import parse_tiles


def three_player_state() -> GameState:
    return GameState.new(
        parse_tiles("123456m258p34679s"),
        dealer="self",
        player_count=3,
    )


def test_three_player_initial_deal_uses_all_108_tiles():
    state = three_player_state()
    assert state.seats == ("self", "right", "left")
    assert state.player_count == 3
    assert state.wall_remaining == 68  # 108 - (14 + 13 + 13)
    assert "opposite" not in state.players


def test_three_player_rejects_opposite_dealer():
    with pytest.raises(ValueError, match="3 人模式"):
        GameState.new(
            parse_tiles("123456m258p3467s"),
            dealer="opposite",
            player_count=3,
        )


def test_three_player_particle_distribution_has_two_opponents():
    state = three_player_state()
    model = ParticleFilter(state, size=100, seed=12)
    particle = model.particles[0]
    assert set(particle.hands) == {"right", "left"}
    assert len(particle.hands["right"]) == 13
    assert len(particle.hands["left"]) == 13
    assert len(particle.wall) == 68


def test_three_player_blood_battle_ends_after_two_winners():
    state = three_player_state()
    state.apply({"type": "hu", "player": "right"})
    assert state.players["self"].active
    assert state.players["left"].active

    state.apply({"type": "hu", "player": "left"})
    assert state.winners == ["right", "left"]
    assert not any(player.active for player in state.players.values())


def test_three_player_strategy_and_cli_save_load(tmp_path):
    session, output, _ = run_command(
        None,
        "new players=3 dealer=self particles=100 max_particles=400 "
        "123456m258p34679s",
    )
    assert session is not None
    assert session.state.player_count == 3
    assert "人数：3" in output

    for command in ("dingque self p", "dingque right m", "dingque left s"):
        session, _, _ = run_command(session, command)
    recommendations = StrategyEngine(session.inference, seed=13).recommend_discards(
        session.state,
        rollout_count=2,
        horizon=2,
    )
    assert recommendations

    path = tmp_path / "three-player.json"
    session.save(path)
    loaded = session.load(path)
    assert loaded.state.player_count == 3
    assert loaded.state.seats == ("self", "right", "left")
