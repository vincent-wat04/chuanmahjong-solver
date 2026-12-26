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

    same_near = ParticleFilter._temporal_discard_likelihood(
        (5, 3, 10, 0), discarded_tile=5, slot=4, hand_size=14
    )
    different_near = ParticleFilter._temporal_discard_likelihood(
        (6, 3, 10, 0), discarded_tile=5, slot=4, hand_size=14
    )
    same_far = ParticleFilter._temporal_discard_likelihood(
        (5, 3, 10, 0), discarded_tile=5, slot=12, hand_size=14
    )
    assert same_near > different_near
    assert same_near > same_far
