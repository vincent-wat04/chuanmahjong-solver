import pytest

from chuanmahjong.layout_model import LayoutPosteriorModel
from chuanmahjong.tiles import parse_tile, parse_tiles


def test_insertion_position_updates_layout_hypotheses():
    model = LayoutPosteriorModel(evidence_power=0.5)
    prior = model.initial()
    hand = parse_tiles("234m456p789s1112s")
    marginal, posterior = model.insertion_update(
        prior,
        hand,
        parse_tile("1m"),
        "g0",
    )
    assert marginal > 0
    assert sum(posterior.values()) == pytest.approx(1.0)
    assert posterior["mps:asc"] > posterior["spm:asc"]


def test_discard_slot_updates_layout_hypotheses_with_noise_floor():
    model = LayoutPosteriorModel(evidence_power=0.35)
    prior = model.initial()
    hand = parse_tiles("123m456p789s11223s")
    marginal, posterior = model.discard_update(
        prior,
        hand,
        parse_tile("1m"),
        slot=1,
    )
    assert marginal > 0
    assert sum(posterior.values()) == pytest.approx(1.0)
    assert all(probability > 0 for probability in posterior.values())


def test_temporal_position_strongly_supports_recent_draw_discard():
    from chuanmahjong.inference import ParticleFilter
    from chuanmahjong.rules import GameState

    state = GameState.new(parse_tiles("123456m258p34679s"), dealer="self")
    particle_filter = ParticleFilter(state, size=100, seed=1, position_mode="strong")
    same_near = particle_filter._temporal_discard_likelihood(
        (5, 3, 10, 0), discarded_tile=5, slot=4, hand_size=14
    )
    different_near = particle_filter._temporal_discard_likelihood(
        (6, 3, 10, 0), discarded_tile=5, slot=4, hand_size=14
    )
    same_far = particle_filter._temporal_discard_likelihood(
        (5, 3, 10, 0), discarded_tile=5, slot=12, hand_size=14
    )
    assert same_near > different_near
    assert same_near > same_far


def test_position_modes_and_grouped_layouts():
    from chuanmahjong.layout_model import PositionMode, PositionSettings

    none = PositionSettings.for_mode(PositionMode.NONE)
    weak = PositionSettings.for_mode(PositionMode.WEAK)
    strong = PositionSettings.for_mode(PositionMode.STRONG)
    assert none.layout_evidence_power == 0
    assert weak.layout_evidence_power < strong.layout_evidence_power
    model = LayoutPosteriorModel(mode="strong")
    gaps = model.expected_insertion_gaps(
        parse_tiles("123m567m258p"),
        parse_tile("4m"),
        "grouped:mps",
    )
    assert gaps


def test_full_position_history_replay_preserves_current_hand():
    import random
    from collections import Counter

    model = LayoutPosteriorModel(mode="strong")
    initial = parse_tiles("123m456p789s1122m")
    history = [
        {"type": "draw", "tile": parse_tile("5m"), "gap": 5},
        {"type": "discard", "tile": parse_tile("5m"), "slot": 6},
    ]
    row, likelihood = model.replay_history(
        initial,
        history,
        "mps:asc",
        random.Random(1),
    )
    assert Counter(row) == Counter(initial)
    assert likelihood > 0


def test_strong_position_rows_survive_resampling_and_history_replay():
    from collections import Counter
    from chuanmahjong.session import GameSession
    from chuanmahjong.simulation import EfficiencyAgent, GameSimulator, RouteMixtureAgent

    agents = {
        "self": EfficiencyAgent(seed=40),
        "right": RouteMixtureAgent(seed=41),
        "left": EfficiencyAgent(seed=42),
    }
    trace = GameSimulator(agents, player_count=3, seed=43).play().trace
    session = GameSession(
        list(trace.initial_hand),
        trace.dealer,
        player_count=3,
        particles=100,
        max_particles=300,
        seed=44,
        position_mode="strong",
    )
    for observed in trace.observed[:20]:
        session.record(observed.event)
    session.inference._resample(
        120,
        {"type": "draw", "player": "right"},
        session.state,
    )
    for particle in session.inference.particles:
        for seat in session.inference.opponents:
            assert Counter(particle.rows[seat]) == Counter(particle.hands[seat])
