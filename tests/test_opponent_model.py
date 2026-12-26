import pytest

from chuanmahjong.inference import ParticleFilter
from chuanmahjong.opponent_model import STRATEGY_MODES, StrategyPosteriorModel
from chuanmahjong.rules import GameState
from chuanmahjong.tiles import parse_tile, parse_tiles


def state_and_model():
    state = GameState.new(parse_tiles("123456m258p34679s"), dealer="self")
    state.apply({"type": "dingque", "player": "right", "suit": "m"})
    return state, ParticleFilter(state, size=100, seed=70)


def test_bayesian_strategy_update_matches_total_probability():
    model = StrategyPosteriorModel()
    prior = {mode: 0.0 for mode in STRATEGY_MODES}
    prior["fast"] = 0.7
    prior["pure_p"] = 0.3
    likelihoods = {mode: 0.1 for mode in STRATEGY_MODES}
    likelihoods["fast"] = 0.8
    likelihoods["pure_p"] = 0.1

    marginal, posterior = model.update_from_action(prior, likelihoods)
    assert marginal == pytest.approx(0.59)
    assert posterior["fast"] == pytest.approx(0.56 / 0.59)
    assert posterior["pure_p"] == pytest.approx(0.03 / 0.59)
    assert sum(posterior.values()) == pytest.approx(1.0)


def test_particles_initialize_strategy_vectors():
    _, particle_filter = state_and_model()
    for particle in particle_filter.particles[:5]:
        assert set(particle.strategies["right"]) == set(STRATEGY_MODES)
        assert sum(particle.strategies["right"].values()) == pytest.approx(1.0)


def test_discard_updates_conditional_route_distribution():
    state, particle_filter = state_and_model()
    state.players["right"].dingque = None
    hand = parse_tiles("123m456m789s35p19p9s")
    prior = {mode: 1 / len(STRATEGY_MODES) for mode in STRATEGY_MODES}
    marginal, posterior = particle_filter._discard_likelihood_and_routes(
        hand,
        parse_tile("5p"),
        state,
        "right",
        prior,
    )
    assert 0 < marginal <= 1
    assert sum(posterior.values()) == pytest.approx(1.0)
    assert posterior != prior


def test_call_nearly_eliminates_seven_pairs_mode():
    model = StrategyPosteriorModel()
    prior = {mode: 1 / len(STRATEGY_MODES) for mode in STRATEGY_MODES}
    posterior = model.condition_on_call(prior, tile=parse_tile("7s"), call="peng")
    assert posterior["seven_pairs"] < 1e-4
    assert posterior["all_pongs"] > prior["all_pongs"]


def test_public_target_suit_depletion_reduces_pure_route_probability():
    state = GameState.new(parse_tiles("123456m258p34679s"), dealer="self")
    hand = parse_tiles("123m2345678999p")
    model = StrategyPosteriorModel()
    before = model.initial(hand, state, "right")
    for tile in range(9, 18):
        state.revealed_counts[tile] = 2
    after = model.initial(hand, state, "right")
    assert after["pure_p"] < before["pure_p"]
    assert after["fast"] > before["fast"]


def test_position_emission_directly_supports_pure_suit_route():
    model = StrategyPosteriorModel()
    row = parse_tiles("123m2345678999p")
    off_suit = model.position_route_likelihoods(
        event_type="discard",
        tile=parse_tile("1m"),
        row=row,
        slot=1,
    )
    target_suit = model.position_route_likelihoods(
        event_type="discard",
        tile=parse_tile("5p"),
        row=row,
        slot=8,
    )
    assert off_suit["pure_p"] > target_suit["pure_p"]
