from chuanmahjong.cli import run_command


def test_cli_minimal_flow(tmp_path):
    session, output, done = run_command(
        None, "new dealer=self particles=200 123456m258p34679s"
    )
    assert session is not None and not done
    session, _, _ = run_command(session, "dingque self p")
    session, output, _ = run_command(session, "ask limit=2 rollouts=3 horizon=2")
    assert "打" in output
    session, strategy_output, _ = run_command(session, "strategy right")
    assert "flexible=" in strategy_output
    assert "fast=" in strategy_output
    session, layout_output, _ = run_command(session, "layout right")
    assert "random=" in layout_output or ":asc=" in layout_output

    path = tmp_path / "game.json"
    session, _, _ = run_command(session, f"save {path}")
    loaded, output, _ = run_command(None, f"load {path}")
    assert loaded is not None
    assert loaded.state.own.dingque == "p"
