from chuanmahjong.cli import run_command


def test_cli_minimal_flow(tmp_path):
    session, output, done = run_command(
        None, "new dealer=self position=strong particles=200 123456m258p34679s"
    )
    assert session is not None and not done
    session, _, _ = run_command(session, "dingque self p")
    session, output, _ = run_command(session, "ask limit=2 rollouts=3 horizon=2")
    assert "打" in output
    session, hybrid_output, _ = run_command(
        session,
        "ask mode=hybrid limit=1 rollouts=2 horizon=2 opponent_actions=1 max_candidates=2",
    )
    assert "牌效率基线" in hybrid_output or "安全改进门槛" in hybrid_output
    session, strategy_output, _ = run_command(session, "strategy right")
    assert "flexible=" in strategy_output
    assert "fast=" in strategy_output
    session, layout_output, _ = run_command(session, "layout right")
    assert "random=" in layout_output or ":asc=" in layout_output
    session, composition_output, _ = run_command(session, "composition right")
    assert "万≈" in composition_output
    session, timing_output, _ = run_command(session, "timing right")
    assert "时间关联" in timing_output

    path = tmp_path / "game.json"
    session, _, _ = run_command(session, f"save {path}")
    loaded, output, _ = run_command(None, f"load {path}")
    assert loaded is not None
    assert loaded.state.own.dingque == "p"
    assert loaded.position_mode == "strong"


def test_ask_recommends_hu_instead_of_discarding_completed_open_hand():
    session, _, _ = run_command(
        None,
        "new players=3 dealer=self particles=100 max_particles=300 "
        "444789m1p5566788s",
    )
    for command in (
        "dingque self p",
        "discard self 1p",
        "discard left 4m",
        "gang self 4m ming left",
        "hu right",
        "draw self 4s",
    ):
        session, _, _ = run_command(session, command)

    session, output, _ = run_command(session, "ask")
    assert "已经构成合法胡牌" in output
    assert "hu self" in output
    assert "1. 打" not in output

    session, hu_output, _ = run_command(session, "hu self")
    assert "self" in session.state.winners
    assert session.state.players["self"].won
    assert "self" in hu_output and "已胡" in hu_output
    assert "left" in hu_output and "结束未胡" in hu_output
