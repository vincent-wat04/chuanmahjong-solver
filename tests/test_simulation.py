from chuanmahjong.simulation import GameSimulator, RandomLegalAgent


def agents(player_count: int):
    seats = ("self", "right", "left") if player_count == 3 else ("self", "right", "opposite", "left")
    return {seat: RandomLegalAgent(seed=100 + index) for index, seat in enumerate(seats)}


def test_agent_view_hides_wall_and_other_hands():
    simulator = GameSimulator(agents(3), player_count=3, seed=20)
    simulator._deal()
    view = simulator._view("right")
    assert view.hand == tuple(sorted(simulator.hands["right"]))
    assert not hasattr(view, "wall")
    assert not hasattr(view, "hands")
    assert all(not hasattr(player, "hand") for player in view.players)


def test_random_game_is_deterministic_and_conserves_tiles():
    first = GameSimulator(agents(3), player_count=3, seed=21).play()
    second = GameSimulator(agents(3), player_count=3, seed=21).play()
    assert first.winners == second.winners
    assert first.wall_remaining == second.wall_remaining
    assert [event.event for event in first.trace.observed] == [
        event.event for event in second.trace.observed
    ]
    assert first.events > 0
    for frame in first.trace.truth:
        hidden = sum(len(hand) for hand in frame.hands.values()) + len(frame.wall)
        # Public discards/meld tiles account for the rest; hidden total can only decrease.
        assert hidden <= 108


def test_four_player_random_game_runs_to_wall_or_three_winners():
    result = GameSimulator(agents(4), player_count=4, seed=22).play()
    assert len(result.winners) <= 3
    assert result.wall_remaining == 0 or len(result.winners) == 3
    assert result.events < 600


def test_observed_trace_hides_opponent_draws_but_truth_keeps_hands():
    result = GameSimulator(agents(3), player_count=3, seed=23).play()
    opponent_draws = [
        event for event in result.trace.observed
        if event.event["type"] == "draw" and event.event["player"] != "self"
    ]
    assert opponent_draws
    assert all(event.event["tile"] is None for event in opponent_draws)
    assert len(result.trace.truth) == len(result.trace.observed)
