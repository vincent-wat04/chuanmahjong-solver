from chuanmahjong.inference import Particle, ParticleFilter
from chuanmahjong.rules import GameState
from chuanmahjong.strategy import StrategyEngine
from chuanmahjong.tiles import parse_tile, parse_tiles, tile_suit


def make_state():
    state = GameState.new(parse_tiles("123456m258p34679s"), dealer="self")
    for seat, suit in {
        "self": "p",
        "right": "m",
        "opposite": "s",
        "left": "p",
    }.items():
        state.apply({"type": "dingque", "player": seat, "suit": suit})
    return state


def test_particle_wall_and_hands_conserve_unknown_tiles():
    state = make_state()
    model = ParticleFilter(state, size=200, seed=3)
    particle = model.particles[0]
    hidden = sum(len(hand) for hand in particle.hands.values()) + len(particle.wall)
    assert hidden == sum(state.unknown_counts())


def test_known_self_draw_conditions_wall():
    state = make_state()
    model = ParticleFilter(state, size=300, seed=4)
    tile = parse_tile("9p")
    before = state.wall_remaining
    model.observe({"type": "draw", "player": "self", "tile": tile}, state)
    assert all(len(particle.wall) == before - 1 for particle in model.particles if particle.weight)


def test_discard_likelihood_uses_opponent_view_and_exhausted_wait():
    state = make_state()
    # Disable dingque for this focused behavior-model test.
    state.players["right"].dingque = None
    model = ParticleFilter(state, size=100, seed=7)
    hand = parse_tiles("123m456m789s35p19p9s")
    four_p = parse_tile("4p")
    five_p = parse_tile("5p")
    eight_p = parse_tile("8p")

    with_live_wait = model._discard_likelihood(hand, five_p, state, "right")
    remaining, _, _ = model._opponent_view_distribution(hand, state)
    # The opponent cannot see our 8p, so it remains unknown from their view.
    assert remaining[eight_p] == 4
    assert remaining[four_p] == 4

    state.revealed_counts[four_p] = 4
    with_exhausted_wait = model._discard_likelihood(hand, five_p, state, "right")
    exhausted_remaining, _, _ = model._opponent_view_distribution(hand, state)
    assert exhausted_remaining[four_p] == 0
    assert with_exhausted_wait > with_live_wait


def test_pass_hu_preserves_random_chance_and_favors_big_hand_explanation():
    state = GameState.new(parse_tiles("123455m258p34679s"), dealer="self")
    five_m = parse_tile("5m")
    state.apply({"type": "discard", "player": "self", "tile": five_m})
    model = ParticleFilter(state, size=100, seed=8)

    ordinary_wait = parse_tiles("123m456m789m123p5m")
    big_hand_wait = parse_tiles("1112223334445m")
    ordinary = Particle({"right": ordinary_wait, "opposite": [], "left": []}, [], 1.0)
    valuable = Particle({"right": big_hand_wait, "opposite": [], "left": []}, [], 1.0)

    model.particles = [ordinary]
    model._observe_pass_hu("right", five_m, state)
    ordinary_pass_weight = ordinary.weight
    model.particles = [valuable]
    model._observe_pass_hu("right", five_m, state)
    valuable_pass_weight = valuable.weight

    assert ordinary_pass_weight > 0  # random/unmodelled passes remain possible
    assert valuable_pass_weight > ordinary_pass_weight


def test_adaptive_target_grows_when_posterior_collapses():
    state = make_state()
    model = ParticleFilter(state, size=200, seed=9, max_size=800)
    target = model._adaptive_target(
        "discard",
        current=200,
        posterior_ess=20,
        survival_ratio=0.10,
        unique_count=20,
    )
    assert target == 400


def test_resampling_rejuvenates_duplicate_particles():
    state = make_state()
    model = ParticleFilter(state, size=100, seed=10, max_size=400)
    original = model.particles[0]
    model.particles = [original.clone() for _ in range(100)]
    for particle in model.particles:
        particle.weight = 0.01
    assert model.unique_particle_count() == 1

    model._resample(200, {"type": "draw", "player": "right"}, state)
    assert model.unique_particle_count() > 1


def test_conditional_reset_respects_cleared_dingque():
    state = make_state()
    event = {"type": "discard", "player": "right", "tile": parse_tile("5p")}
    state.apply(event)
    model = ParticleFilter(state, size=100, seed=11, max_size=400)
    model.reset_from_state(state, target_size=200, event=event)
    assert all(
        all(tile_suit(tile) != "m" for tile in particle.hands["right"])
        for particle in model.particles
    )


def test_strategy_only_recommends_dingque_tiles():
    state = make_state()
    model = ParticleFilter(state, size=200, seed=5)
    engine = StrategyEngine(model, seed=6)
    recommendations = engine.recommend_discards(state, rollout_count=5, horizon=3)
    assert recommendations
    assert all(tile_suit(item.tile) == "p" for item in recommendations)
    assert all(0 <= item.risk["any_win"] <= 1 for item in recommendations)
    assert all(item.completion_standard_error >= 0 for item in recommendations)


def test_absence_of_peng_softly_downweights_pair_hands():
    state = GameState.new(parse_tiles("123456m258p34679s"), dealer="self")
    tile = parse_tile("7s")
    state.apply({"type": "discard", "player": "self", "tile": tile})
    model = ParticleFilter(state, size=100, seed=14)
    with_pair = parse_tiles("77s123m456m258p89s")
    without_pair = parse_tiles("12s123m456m258p99s")
    first = Particle({"right": with_pair, "opposite": [], "left": []}, [], 0.5)
    second = Particle({"right": without_pair, "opposite": [], "left": []}, [], 0.5)
    first.strategies["right"] = model.strategy_model.initial(with_pair, state, "right")
    second.strategies["right"] = model.strategy_model.initial(without_pair, state, "right")
    model.particles = [first, second]
    model.opponents = ("right",)
    model._observe_closed_response_window(state)
    assert first.weight < second.weight
