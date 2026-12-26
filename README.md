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

### 阶段与位置数据

`stage.py` 按初始牌墙比例区分开局、中局、尾局和残局。跨阶段时，对仍在局玩家施加低权重牌形先验：越接近残局，完全散牌候选的权重越低，成牌、对子和顺子/间张结构较多的候选权重越高。8 局深轨迹消融中，阶段先验使行动 NLL 从 `4.6307` 降到 `4.4661`，但隐藏牌 MSE 从 `0.4541` 小幅升到 `0.4565`。系统也记录清缺时间，但 10 局无位置消融中其行动 NLL 为启用 `4.237747`、关闭 `4.237720`，没有改善，因此 `clear_timing_weight` 默认设为 `0`，仅保留为待真实数据校准的可选特征。

位置模式可在开局配置：

```text
new position=none ...    # 完全忽略位置
new position=weak ...    # 低权重位置似然
new position=strong ...  # 有序物理牌列、搭子布局和历史重放
```

`draw ... insert=g5` 和 `discard ... slot=11` 会进入位置与时间模型。Strong 模式下，每个粒子维护完整从左到右牌列、稳定花色区域、严格排序/按搭子分组/随机布局、最近候选摸牌及全部位置事件。粒子变异后会从当前手牌反推初始牌列并重放位置历史；不匹配仍保留观察错误和随机整理概率。位置事件还会直接更新清一色策略 emission。使用：

```text
layout right
composition right
timing right
```

8 局、每局前 20 个事件的三档消融（修复 `none` 模式仍受牌列签名影响的问题后）：

```text
                 None       Weak       Strong
隐藏牌 MSE       0.4512     0.4499     0.4733
行动 NLL         3.4522     3.9350     3.6989
```

Weak 对隐藏牌 MSE 仅改善约 0.3%，但行动 NLL 恶化约 14%；Strong 同时恶化隐藏牌 MSE 和行动 NLL。8 局成对 Hybrid 决策中三档平均净分、胡牌率和点炮完全相同；Strong 约 `0.98%` 决策通过覆盖门槛，但没有改变最终结果。

因此默认模式已改为 `position=none`。Weak 和 Strong 保留为实验选项，用于真实玩家数据校准；当前模拟证据不支持默认开启位置。这个结果也说明“位置理论上含有信息”并不等于当前排序/搭子模型能正确提取它。

### 当前搜索

推荐包含：

1. 精确枚举合法弃牌；
2. 精确计算距离“只差一张即可胡”还需几次改善以及实际有效牌；
3. 从粒子模型估计点炮、一炮多响和碰杠风险；
4. 从后验抽取隐藏世界，并按每个粒子的 `P(Z | H)` 混合策略生成对手未来弃牌和过胡；
5. 对手未来弃牌可以直接让己方荣和，也会改变公开牌与后续风险；
6. 使用同一组 rollout 随机种子比较所有己方候选，降低候选间模拟噪声；
7. 组合成可解释排名。

默认每个候选运行 60 条轨迹、观察未来 8 次己方摸牌；每条轨迹最多显式生成 6 次策略条件对手行动，之后使用合法随机行动控制成本。三人模式最多模拟两名对手，四人模式最多三名。固定预算：

```text
ask rollouts=200 horizon=8 opponent_actions=12
```

自适应预算会先给所有候选少量轨迹，只给置信区间重叠的领先候选追加计算：

```text
ask mode=adaptive rollouts=50 batch=50 max_rollouts=1000 horizon=8 opponent_actions=12
```

混合安全策略以纯牌效率为基线，只评估预筛选前四个候选；使用相同隐藏粒子和未来随机数计算相对基线的成对净分差。只有单侧 95% 置信下界大于零时才允许 Bayesian 覆盖，否则完全采用 Efficiency：

```text
ask mode=hybrid rollouts=30 horizon=5 opponent_actions=4 confidence_z=1.64
```

rollout 使用独立的 `PosteriorRolloutEngine`，并按可配置川麻规则结算普通胡、清一色、七对、龙七对、碰碰胡、金钩钓、自摸、杠、花猪和查叫。候选行动按预计净分和最差 20% 收益排序；模拟优势未超过不确定区间时，回退到牌效率基线。

成牌率的蒙特卡洛标准误差按 `sqrt(p(1-p)/N)` 输出。60 条轨迹在最坏的 `p=50%` 附近标准误差约 6.45 个百分点，95% 采样误差约 ±12.7 个百分点；200 条约 ±6.9 个百分点。输出属于决策辅助，不是数学上的必胜解。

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
- 使用同一隐藏手牌后验的随机合法行动基线，以及知道真实手牌的 oracle 随机合法基线；
- 胡牌率、头游率、点炮、平均净分和最差 20% 净分；
- Bayesian 减 Efficiency 的成对净分差和 bootstrap 95% 区间。

最近一轮 20 局、12-rollout 的机制诊断中，Efficiency/Bayesian 胡牌率均为 95%，头游率为 60%/55%，平均净分为 `0.65/0.25`，成对净分差为 `-0.40`，95% 区间 `[-1.60, 0.35]`。区间包含零，因此不能认定 Bayesian 更差或更好。

混合策略在一组 10 局测试中没有发现足够显著的覆盖机会，行为与 Efficiency 完全一致；在另一组 15 局测试中仅约 `0.46%` 决策通过覆盖门槛，平均净分为 Efficiency `0.53`、Bayesian `0.93`、Hybrid `1.33`，Hybrid 相对 Efficiency 的成对差为 `+0.80`，bootstrap 区间 `[0.00, 2.40]`。样本和覆盖次数都很少，这只能验证安全回退与偶尔覆盖机制，不能证明稳定优势。

测试结果暴露出隐藏手牌误差和短 horizon rollout 仍主导决策，混合版本因此默认保留牌效率，只在成对模拟给出统计证据时使用 Bayesian 信息。

模拟 Agent 和推断模型并不完全共享决策公式；Lookahead Agent 用于检查模型失配下的表现，避免模型仅在“自己生成的数据”上证明自己。

## 离线推断与校准

- `hmm.py`：经过完整路径枚举验证的 forward、backward、smoothed posterior 和 Viterbi；
- `strategy_smoothing.py`：在模拟真实手牌轨迹上对策略模式做离线 smoothing；
- `particle_smoothing.py`：记录粒子祖先并支持 ancestor tracing 和 FFBSi 风格后向采样；
- `templates.py`：精确枚举胡牌模板，计算多元超几何先验，并生成条件胡牌粒子；
- `calibration.py`：严格分离训练/验证轨迹，按策略交叉熵或下一弃牌 NLL 选择参数；
- `simulation/oracle.py`：用共同未来随机数计算候选行动 oracle value 和 decision regret。

这些 smoothing 工具只用于离线复盘和参数校准，实时 CLI 决策仍只使用截至当前事件的 forward posterior。

## 测试

```bash
python -m pytest
```
