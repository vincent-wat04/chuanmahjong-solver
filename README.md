# 川麻 Solver（CLI）

川麻逻辑、对手推断和模拟评估工具：精确计算己方手牌，用 Rao-Blackwellized 粒子过滤联合推断对手暗牌与策略模式，并通过信息隔离的智能 Agent 比赛验证升级效果。

## “距离听牌还差几步”是什么

这里的“听牌”只表示一个明确状态：**当前手牌再得到一张合适的牌，就能组成合法胡牌**。例如已经有四组牌，只剩单独一张 `5s`，再得到一张 `5s` 组成对子，就可以胡。

程序内部保留传统函数名 `shanten` 以兼容麻将算法资料，但策略代码和 CLI 使用更直观的 `steps_to_ready`：

- `-1`：现在已经组成胡牌；
- `0`：现在只差一张合适的牌即可胡；
- `1`：还需要至少一次有效的摸打改善，才能进入“只差一张”的状态；
- `2`：还需要至少两次有效改善。

一次弃牌让这个数字从 `2` 变成 `1`，表示它缩短了到“只差一张即可胡”的最短距离。

## 当前规则

- 支持三人或四人开局；三人模式仍使用全部 108 张牌。
- 108 张万、筒、条；不换三张，不允许吃。
- 公开定缺，己方缺门未清时强制先打缺门。
- 血战到底，支持一炮多响的风险计算。
- 支持碰、明杠、暗杠、加杠、胡。
- 手牌算法支持普通胡、四川七对和龙七对结构。
- 清一色、七对方向会进入推荐解释；完整番数结算尚未加入。

## 安装和运行

需要 Python 3.11 或更高版本，不依赖第三方运行库。

```bash
python -m pip install -e .
chuanmj
```

也可以直接运行：

```bash
PYTHONPATH=src python -m chuanmahjong
```

## 示例

庄家是自己，所以初始输入 14 张。四人模式：

```text
new dealer=self particles=1500 max_particles=6000 123456m258p34679s
dingque self p
dingque right m
dingque opposite s
dingque left p
ask limit=3 rollouts=80
```

三人模式使用 `self/right/left` 三个座位，开局发出 40 张牌，牌墙剩余 68 张；两人胡牌后血战结束：

```text
new players=3 dealer=self particles=1500 max_particles=6000 123456m258p34679s
dingque self p
dingque right m
dingque left s
ask limit=3 rollouts=80
```

记录其他玩家事件：

```text
discard self 8p
draw right ? insert=g5
discard right 7s slot=11
pass opposite hu
peng opposite 7s right
draw opposite ? insert=g2
discard opposite 1m slot=3
```

己方摸牌并请求建议：

```text
draw self 8m
ask
strategy right
layout right
```

保存、恢复和撤销：

```text
save game-001.json
undo
load game-001.json
```

输入 `help` 查看所有命令。

## 推断边界

### 硬约束

牌数守恒、定缺、暗牌数量、碰杠所需牌数会直接排除不可能的暗牌样本。

### 软证据

弃牌选择使用行动玩家当时的信息视角：候选玩家自己的手牌、公开弃牌、碰杠和牌墙张数。它不会读取粒子中实际抽到的牌墙，也不会把 solver 己方手牌当成对手已知信息。对每种候选弃牌，程序精确枚举下一摸能够让整手牌距离缩短的牌，并用条件剩余数量计算下一摸改善概率。比如 `35p` 依赖 `4p`；公开的 `4p` 越多，保留该搭子的改善概率越低，随后拆掉 `5p` 会更符合该候选手牌。系统仍保留 10% 的随机行为概率，避免把一次非标准打法误判为绝对信息。

`pass 玩家 hu` 表示该玩家没有胡最近的弃牌。不能胡该牌的候选手牌基本保持权重；本来能够胡的候选会降权，但不会被删除。若其暗牌仍有清一色、七对、龙七对、碰碰胡或金钩钓升级路线，过胡概率会提高，同时保留至少 5% 的随机过胡空间。

### 自适应后验采样

每个事件按以下顺序处理：

1. 用牌数、定缺、碰杠数量等确定信息删除不可能状态；
2. 用弃牌选择、活张数量和过胡路线计算软似然；
3. 归一化得到新的后验权重；
4. 检查存活比例、重采样前有效样本量和不同暗牌状态数量；
5. 后验塌缩严重时自动扩大粒子池，连续稳定后逐步缩回基础数量；
6. 从后验系统重采样；
7. 对复制粒子执行暗牌与牌墙之间的受约束交换，以近似后验边际为接受概率，恢复状态多样性。

默认基础数量为 1500，上限为 6000，可通过 `particles` 和 `max_particles` 修改。若全部粒子冲突，系统会按当前确定信息条件重建；例如某家定缺万后合法打出非万牌，重建时会强制该家在当时没有万牌。条件重建会丢失部分早期软行为信息，因此 CLI 会给出警告。

CLI 显示的是重采样前的有效样本量、存活率以及重采样后的不同状态数。重采样复制出来的相同粒子不会再被误报为独立信息。

### 联合手牌与策略后验

每个粒子表示一种隐藏手牌和牌墙分配，粒子权重近似 `P(H | observations)`。粒子内部为每个对手完整保存 `flexible`、`fast`、三门清一色、七对、碰碰胡和防守模式的概率向量，近似 `P(Z | H, observations)`，而不是给粒子随机指定单一路线。

观察到动作后，程序先按每个策略专家计算动作似然，再用全概率公式得到粒子的边际似然：

```text
P(action | H) = Σz P(action | H, Z=z) P(Z=z | H)
```

该边际似然更新粒子权重；同一次动作也用贝叶斯公式更新粒子内部策略概率。碰牌会把七对概率降到接近零，过胡会相对提升仍有大牌升级空间的模式。使用 `strategy 玩家` 查看全局策略后验。

### 位置数据

`draw ... insert=g5` 和 `discard ... slot=11` 现在会进入独立的位置似然模型。模型维护六种花色顺序、升降序和随机理牌假设，并用降温后的似然更新粒子，避免一次位置观察错误就排除真实手牌。使用 `layout 玩家` 查看理牌模式后验。

### 当前搜索

推荐包含：

1. 精确枚举合法弃牌；
2. 精确计算距离“只差一张即可胡”还需几次改善以及实际有效牌；
3. 从粒子模型估计点炮、一炮多响和碰杠风险；
4. 对未来若干次己方摸牌进行进攻模拟；
5. 组合成可解释排名。

当前模拟会近似扣除其他在局玩家每轮消耗的摸牌，但还不是完整的信息集 MCTS。输出属于决策辅助，不是数学上的必胜解。

## 模拟与升级评估

`chuanmahjong.simulation` 提供完整的三人/四人摸打、定缺、碰杠、过胡、一炮多响和血战流程。每个 Agent 只能收到自己的暗牌和公开信息；`GroundTruthTrace` 另行保存真实暗牌、牌墙和策略标签，避免测试时信息泄漏。

内置 Agent：

- `RandomLegalAgent`：合法随机基线；
- `EfficiencyAgent`：独立的整手牌效率基线；
- `RouteMixtureAgent`：带真实动态策略标签的混合路线 Agent；
- `LookaheadAgent`：不复用推断专家公式的随机前瞻 Agent；
- `BayesianSolverAgent`：闭环使用实时后验和当前决策器。

运行可复现 benchmark：

```bash
chuanmj-benchmark --games 5 --particles 200 --seed 900 --metric-events 30
```

或：

```bash
PYTHONPATH=src python -m chuanmahjong.simulation.benchmark --games 5
```

报告包含：

- 隐藏牌数量均方误差和精确数量 log loss；
- 策略模式交叉熵、Brier score 和 Top-1；
- 下一弃牌负对数似然、Top-1 和 Top-3；
- 相同发牌种子下效率基线与 Bayesian solver 的胡牌率、头游率和每局点炮次数。

模拟 Agent 和推断模型并不完全共享决策公式；Lookahead Agent 用于检查模型失配下的表现，避免模型仅在“自己生成的数据”上证明自己。

## 测试

```bash
python -m pytest
```
