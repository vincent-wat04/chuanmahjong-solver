from chuanmahjong.hand import is_win
from chuanmahjong.inference import ParticleFilter
from chuanmahjong.rules import GameState
from chuanmahjong.templates import (
    feasible_winning_templates,
    template_prior_probability,
    winning_hand_templates,
)
from chuanmahjong.tiles import from_counts, parse_tile, parse_tiles


def test_exact_templates_all_complete_with_winning_tile():
    tile = parse_tile("5p")
    templates = winning_hand_templates(tile, open_melds=2, dingque="m")
    assert templates
    for template in templates[:100]:
        hand = from_counts(template) + [tile]
        assert is_win(hand, open_melds=2, dingque="m")


def test_template_prior_and_conditional_particle_generation():
    state = GameState.new(parse_tiles("123456m258p34679s"), dealer="self", player_count=3)
    state.players["right"].dingque = "m"
    particle_filter = ParticleFilter(state, size=100, max_size=300, seed=100)
    tile = parse_tile("5p")
    probability, template_count = particle_filter.winning_template_prior("right", tile, state)
    assert template_count > 0
    assert 0 <= probability <= 1

    particles = particle_filter.conditional_winning_particles(
        "right", tile, state, count=5
    )
    assert len(particles) == 5
    for particle in particles:
        assert is_win(
            particle.hands["right"] + [tile],
            state.players["right"].open_meld_count,
            state.players["right"].dingque,
        )
