"""Interactive command-line interface."""

from __future__ import annotations

import shlex
import sys
from pathlib import Path

from .hand import is_win
from .rollout import AdaptiveRolloutBudget
from .scoring import recognize_patterns
from .session import GameSession
from .strategy import StrategyEngine, format_recommendations
from .tiles import SUIT_NAMES, format_tile, format_tiles, parse_tile, parse_tiles

SEAT_ALIASES = {
    "self": "self",
    "me": "self",
    "我": "self",
    "right": "right",
    "下家": "right",
    "opposite": "opposite",
    "对家": "opposite",
    "left": "left",
    "上家": "left",
}

HELP = """
命令：
  new [players=3|4] [position=none|weak|strong] [dealer=玩家] [particles=1500] [max_particles=6000] 牌...
      新开一局。牌可写成 123m456p789s，也可逐张输入。
  dingque 玩家 m|p|s
  draw 玩家 牌|? [insert=g5]
  discard 玩家 牌 [slot=11]
  peng 玩家 牌 来源玩家
  gang 玩家 牌 ming|an|add [来源玩家]
  hu 玩家 [牌]
  pass 玩家 hu              记录该玩家对最近弃牌没有胡
  ask [mode=fixed|adaptive|hybrid] [limit=5] [rollouts=60] [max_rollouts=1000] [horizon=8] [opponent_actions=6]
  possession 玩家 牌       查看该玩家持有此牌数量的概率
  strategy 玩家            查看该玩家当前策略模式后验
  layout 玩家              查看该玩家理牌顺序后验
  composition 玩家         查看花色张数和各槽位花色概率
  timing 玩家              查看最近弃牌为上一摸牌的后验概率
  state                     查看当前局面
  undo                      撤销上一事件
  save 路径 / load 路径
  help / quit

玩家：self/我、right/下家、left/上家；四人模式另有 opposite/对家
牌：m=万，p=筒，s=条，例如 5m、8p、3s。
""".strip()


def _seat(value: str) -> str:
    try:
        return SEAT_ALIASES[value]
    except KeyError as exc:
        raise ValueError(f"未知玩家 {value!r}") from exc


def _options(tokens: list[str]) -> tuple[list[str], dict[str, str]]:
    positional: list[str] = []
    options: dict[str, str] = {}
    for token in tokens:
        if "=" in token:
            key, value = token.split("=", 1)
            options[key.lstrip("-")] = value
        else:
            positional.append(token)
    return positional, options


def _show_state(session: GameSession) -> str:
    state = session.state
    lines = [
        f"人数：{state.player_count}  庄家：{state.dealer}  牌墙：{state.wall_remaining}  位置：{session.position_mode}  已胡：{', '.join(state.winners) or '无'}",
        f"己方手牌（{len(state.own.hand or [])}）：{format_tiles(state.own.hand or [])}",
    ]
    for seat in state.seats:
        player = state.players[seat]
        dingque = SUIT_NAMES.get(player.dingque, "未定")
        melds = " ".join(f"{meld.kind}:{format_tile(meld.tile)}" for meld in player.melds) or "无"
        discards = " ".join(format_tile(item.tile) for item in player.discards) or "无"
        if player.won:
            status = "已胡"
        elif player.active:
            status = "在局"
        else:
            status = "结束未胡"
        lines.append(
            f"{seat:8} 暗牌={player.concealed_count:2} 缺={dingque} "
            f"副露=[{melds}] 弃牌=[{discards}] {status}"
        )
    diagnostics = session.inference.last_diagnostics
    lines.append(
        "后验粒子："
        f"当前={len(session.inference.particles)}/{session.inference.max_size} "
        f"更新前有效≈{diagnostics.posterior_ess:.0f} "
        f"存活={diagnostics.survival_ratio:.1%} "
        f"不同状态={diagnostics.unique_after} "
        f"{'已重采样' if diagnostics.resampled else '未重采样'}"
    )
    return "\n".join(lines)


def _winning_hand_message(session: GameSession) -> str | None:
    player = session.state.own
    hand = player.hand or []
    if not is_win(hand, player.open_meld_count, player.dingque):
        return None
    meld_tiles = [meld.tile for meld in player.melds for _ in range(meld.size)]
    patterns = recognize_patterns(
        hand,
        meld_tiles,
        open_melds=player.open_meld_count,
        dingque=player.dingque,
    )
    pattern_text = "、".join(patterns.patterns)
    if patterns.roots:
        pattern_text += f"，根={patterns.roots}"
    return (
        "当前手牌已经构成合法胡牌。\n"
        f"牌型：{pattern_text}\n"
        "建议：输入 `hu self`，不要再弃牌。"
    )


def run_command(session: GameSession | None, line: str) -> tuple[GameSession | None, str, bool]:
    tokens = shlex.split(line)
    if not tokens:
        return session, "", False
    command, args = tokens[0].lower(), tokens[1:]

    if command in {"quit", "exit", "q"}:
        return session, "", True
    if command in {"help", "?"}:
        return session, HELP, False

    if command == "new":
        positional, options = _options(args)
        if not positional:
            raise ValueError("new 需要输入己方手牌")
        hand = parse_tiles("".join(positional))
        player_count = int(options.get("players", "4"))
        dealer = _seat(options.get("dealer", "self" if len(hand) == 14 else "right"))
        particles = int(options.get("particles", "1500"))
        max_particles = int(options.get("max_particles", str(min(12_000, particles * 4))))
        seed = int(options.get("seed", "0"))
        position_mode = options.get("position", "none").lower()
        if position_mode not in {"none", "weak", "strong"}:
            raise ValueError("position 必须是 none、weak 或 strong")
        session = GameSession(
            hand,
            dealer,
            player_count=player_count,
            particles=particles,
            max_particles=max_particles,
            seed=seed,
            position_mode=position_mode,
        )
        return session, "新对局已建立。\n" + _show_state(session), False

    if command == "load":
        if len(args) != 1:
            raise ValueError("用法：load 路径")
        session = GameSession.load(args[0])
        return session, "对局已加载。\n" + _show_state(session), False

    if session is None:
        raise ValueError("请先使用 new 建立对局，或使用 load 加载对局")

    if command == "dingque":
        if len(args) != 2:
            raise ValueError("用法：dingque 玩家 m|p|s")
        event = {"type": "dingque", "player": _seat(args[0]), "suit": args[1].lower()}
        session.record(event)
        output = "已记录定缺。"
    elif command == "draw":
        positional, options = _options(args)
        if len(positional) != 2:
            raise ValueError("用法：draw 玩家 牌|? [insert=g5]")
        seat = _seat(positional[0])
        tile = None if positional[1] == "?" else parse_tile(positional[1])
        event = {"type": "draw", "player": seat, "tile": tile}
        if "insert" in options:
            event["insert"] = options["insert"]
        session.record(event)
        output = "已记录摸牌。"
    elif command == "discard":
        positional, options = _options(args)
        if len(positional) != 2:
            raise ValueError("用法：discard 玩家 牌 [slot=11]")
        event = {
            "type": "discard",
            "player": _seat(positional[0]),
            "tile": parse_tile(positional[1]),
        }
        if "slot" in options:
            event["slot"] = int(options["slot"])
        session.record(event)
        output = "已记录弃牌。"
    elif command == "peng":
        if len(args) != 3:
            raise ValueError("用法：peng 玩家 牌 来源玩家")
        event = {
            "type": "peng",
            "player": _seat(args[0]),
            "tile": parse_tile(args[1]),
            "source": _seat(args[2]),
        }
        session.record(event)
        output = "已记录碰牌。"
    elif command == "gang":
        if len(args) not in {3, 4}:
            raise ValueError("用法：gang 玩家 牌 ming|an|add [来源玩家]")
        kind = args[2]
        event = {
            "type": "gang",
            "player": _seat(args[0]),
            "tile": parse_tile(args[1]),
            "kind": kind,
        }
        if kind == "ming":
            if len(args) != 4:
                raise ValueError("明杠必须提供来源玩家")
            event["source"] = _seat(args[3])
        session.record(event)
        output = "已记录杠牌。"
    elif command == "hu":
        if len(args) not in {1, 2}:
            raise ValueError("用法：hu 玩家 [牌]")
        event = {"type": "hu", "player": _seat(args[0])}
        if len(args) == 2:
            event["tile"] = parse_tile(args[1])
        session.record(event)
        output = "已记录胡牌。\n" + _show_state(session)
    elif command == "pass":
        if len(args) != 2 or args[1].lower() != "hu":
            raise ValueError("用法：pass 玩家 hu")
        event = {"type": "pass_hu", "player": _seat(args[0])}
        session.record(event)
        output = "已记录过胡，并按大牌升级潜力更新对手手牌权重。"
    elif command == "ask":
        winning_message = _winning_hand_message(session)
        if winning_message is not None:
            return session, winning_message, False
        _, options = _options(args)
        engine = StrategyEngine(session.inference)
        horizon = int(options.get("horizon", "8"))
        opponent_actions = int(options.get("opponent_actions", "6"))
        mode = options.get("mode", "fixed").lower()
        if options.get("adaptive", "false").lower() in {"1", "true", "yes"}:
            mode = "adaptive"
        if mode not in {"fixed", "adaptive", "hybrid"}:
            raise ValueError("ask mode 必须是 fixed、adaptive 或 hybrid")
        if mode == "hybrid":
            recommendations = engine.recommend_discards_hybrid(
                session.state,
                rollout_count=int(options.get("rollouts", "30")),
                horizon=horizon,
                opponent_action_limit=opponent_actions,
                confidence_z=float(options.get("confidence_z", "1.64")),
                downside_weight=float(options.get("downside_weight", "0.25")),
                max_candidates=int(options.get("max_candidates", "4")),
            )
        elif mode == "adaptive":
            recommendations = engine.recommend_discards_adaptive(
                session.state,
                budget=AdaptiveRolloutBudget(
                    initial_per_action=int(options.get("rollouts", "50")),
                    batch_size=int(options.get("batch", "50")),
                    max_per_action=int(options.get("max_rollouts", "1000")),
                ),
                horizon=horizon,
                opponent_action_limit=opponent_actions,
            )
        else:
            recommendations = engine.recommend_discards(
                session.state,
                rollout_count=int(options.get("rollouts", "60")),
                horizon=horizon,
                opponent_action_limit=opponent_actions,
            )
        output = format_recommendations(recommendations, int(options.get("limit", "5")))
    elif command == "possession":
        if len(args) != 2:
            raise ValueError("用法：possession 玩家 牌")
        seat, tile = _seat(args[0]), parse_tile(args[1])
        if seat == "self":
            amount = (session.state.own.hand or []).count(tile)
            output = f"己方持有 {format_tile(tile)}：{amount} 张（确定）"
        else:
            distribution = session.inference.tile_possession(seat, tile)
            output = "  ".join(f"{amount}张={probability:.1%}" for amount, probability in distribution.items())
    elif command == "strategy":
        if len(args) != 1:
            raise ValueError("用法：strategy 玩家")
        seat = _seat(args[0])
        probabilities = session.inference.strategy_probabilities(seat)
        output = "  ".join(
            f"{mode}={probability:.1%}"
            for mode, probability in sorted(
                probabilities.items(),
                key=lambda item: item[1],
                reverse=True,
            )
        )
    elif command == "layout":
        if len(args) != 1:
            raise ValueError("用法：layout 玩家")
        seat = _seat(args[0])
        probabilities = session.inference.layout_probabilities(seat)
        output = "  ".join(
            f"{mode}={probability:.1%}"
            for mode, probability in sorted(
                probabilities.items(),
                key=lambda item: item[1],
                reverse=True,
            )[:6]
        )
    elif command == "composition":
        if len(args) != 1:
            raise ValueError("用法：composition 玩家")
        seat = _seat(args[0])
        composition = session.inference.position_composition(seat)
        expected = composition["expected_suit_counts"]
        zones = composition["slot_suit_probabilities"]
        expected_line = "  ".join(
            f"{SUIT_NAMES[suit]}≈{expected[suit]:.1f}张" for suit in "mps"
        )
        zone_lines = [
            f"slot {index + 1}: "
            + " ".join(f"{suit}={probability:.0%}" for suit, probability in values.items())
            for index, values in enumerate(zones)
        ]
        output = expected_line + ("\n" + "\n".join(zone_lines) if zone_lines else "")
    elif command == "timing":
        if len(args) != 1:
            raise ValueError("用法：timing 玩家")
        seat = _seat(args[0])
        probability = session.inference.temporal_draw_probabilities.get(seat)
        output = (
            "尚无可用的摸牌-弃牌时间关联"
            if probability is None
            else f"最近弃牌与上一摸牌同值的后验概率：{probability:.1%}"
        )
    elif command == "state":
        output = _show_state(session)
    elif command == "undo":
        event = session.undo()
        output = f"已撤销：{event}"
    elif command == "save":
        if len(args) != 1:
            raise ValueError("用法：save 路径")
        session.save(args[0])
        output = f"已保存到 {Path(args[0]).resolve()}"
    else:
        raise ValueError(f"未知命令 {command!r}，输入 help 查看帮助")

    if session.last_warning:
        output += "\n警告：" + session.last_warning
    return session, output, False


def main() -> None:
    print("川麻 Solver 0.3。输入 help 查看命令。")
    session: GameSession | None = None
    while True:
        try:
            line = input("chuanmj> ")
        except (EOFError, KeyboardInterrupt):
            print()
            return
        try:
            session, output, should_quit = run_command(session, line)
            if output:
                print(output)
            if should_quit:
                return
        except Exception as exc:  # CLI boundary: present a concise recoverable error.
            print(f"错误：{exc}", file=sys.stderr)


if __name__ == "__main__":
    main()
