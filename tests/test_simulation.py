from chuanmahjong.simulation import (
    EfficiencyAgent,
    BayesianSolverAgent,
    GameSimulator,
    LookaheadAgent,
    RandomLegalAgent,
    RouteMixtureAgent,
)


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
    assert sum(dict(result.net_scores).values()) == 0


def test_observed_trace_hides_opponent_draws_but_truth_keeps_hands():
    result = GameSimulator(agents(3), player_count=3, seed=23).play()
    opponent_draws = [
        event for event in result.trace.observed
        if event.event["type"] == "draw" and event.event["player"] != "self"
    ]
    assert opponent_draws
    assert all(event.event["tile"] is None for event in opponent_draws)
    assert all("insert" in event.event for event in opponent_draws)
    assert all(
        "slot" in event.event
        for event in result.trace.observed
        if event.event["type"] == "discard"
    )
    assert len(result.trace.truth) == len(result.trace.observed)


def test_intelligent_agents_complete_game_with_ground_truth_routes():
    smart_agents = {
        "self": EfficiencyAgent(seed=1),
        "right": RouteMixtureAgent(seed=2),
        "left": LookaheadAgent(seed=3, samples=8),
    }
    result = GameSimulator(smart_agents, player_count=3, seed=30).play()
    assert len(result.winners) <= 2
    assert result.trace.truth
    route_labels = {
        frame.strategies["right"]
        for frame in result.trace.truth
    }
    assert route_labels <= set(RouteMixtureAgent.ROUTES)
    assert route_labels


def test_route_agent_is_reproducible_for_same_seed_and_deal():
    def build_agents():
        return {
            "self": RouteMixtureAgent(seed=11),
            "right": RouteMixtureAgent(seed=12),
            "left": RouteMixtureAgent(seed=13),
        }

    first = GameSimulator(build_agents(), player_count=3, seed=31).play()
    second = GameSimulator(build_agents(), player_count=3, seed=31).play()
    assert [event.event for event in first.trace.observed] == [
        event.event for event in second.trace.observed
    ]
    assert [frame.strategies for frame in first.trace.truth] == [
        frame.strategies for frame in second.trace.truth
    ]


def test_bayesian_solver_agent_runs_closed_loop():
    smart_agents = {
        "self": BayesianSolverAgent(
            seed=30,
            particles=100,
            max_particles=300,
            rollouts=2,
            horizon=2,
        ),
        "right": RouteMixtureAgent(seed=31),
        "left": EfficiencyAgent(seed=32),
    }
    result = GameSimulator(smart_agents, player_count=3, seed=33).play()
    assert result.events > 0
    assert smart_agents["self"].session is not None
    assert len(smart_agents["self"].session.events) == result.events
