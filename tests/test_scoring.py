from chuanmahjong.scoring import recognize_patterns
from chuanmahjong.tiles import parse_tiles


def test_recognizes_long_seven_pairs_and_pure_suit():
    result = recognize_patterns(parse_tiles("11112233445566m"))
    assert result.patterns == ("龙七对", "清一色")
    assert result.roots == 1


def test_recognizes_all_pongs():
    result = recognize_patterns(parse_tiles("111222m333444p55s"))
    assert "碰碰胡" in result.patterns


def test_recognizes_golden_hook():
    result = recognize_patterns(
        parse_tiles("55m"),
        parse_tiles("1111222233334444m"),
        open_melds=4,
    )
    assert "金钩钓" in result.patterns
    assert "清一色" in result.patterns
