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
