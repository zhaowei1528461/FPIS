# 南湖多车交互场景生成与残差 PPO

实现借鉴 [DriveVerse](https://arxiv.org/abs/2612.17071) 中场景编排和在线参与车控制的分工。这里由本地 Qwen 编排事件，PyTorch PPO 逐帧控制一辆背景车，SUMO 负责背景车动力学与跟驰。主车可使用原 SafeDreamer Stage 2 流程。独立验证入口默认使用原 OnsiteController 跟踪 5.2 m/s 的目标速度。

只有独立入口读到 `policy=qwen_residual` 或 Stage 2 指定 `nanhu_adversarial.scenario_config` 时才启用。原时序 PPO 的离散联合动作和 Stage 2 的 GA2AD 仍可单独训练。旧策略与新策略使用不同的权重规格。

## 动态任务与调度实验

在 `sumo_carla_cosim` 下使用独立配置 `examples/qwen_dynamic.json`。默认使用本机 Ollama 的 `qwen2.5:3b` 和南湖地图 `scenarios/nanhu_course_map`，从课程场景 401 顺序开始。要对比固定队列，将配置换回 `examples/qwen_semantic.json`。两个实验的网络、动作和语义奖励相同。

```bash
python -B -u train_traffic_ppo.py --config examples/qwen_dynamic.json \
  --steps 10000 --rollout-steps 256 --skip-invalid-plans --dashboard --realtime
```

打开 [实时地图](http://127.0.0.1:8765/)。右侧显示本回合实际接管次数、覆盖率和每辆车的触发条件、时长与前置依赖。终端的 `episode_summary` 按回合统计，`samples` 所在行仍按训练批次统计。中途停止时通过 `reason` 区分 `interrupted`、`step_limit` 和正常回合结束。若要比较不同模型，先用 `ollama list` 确认本地标签，再在命令后加 `--qwen-model 实际标签`。最终标签写入运行目录的 `config.json`。保留相同场景、种子和初始权重做对照。

### 任务生成和调度

1. `interaction.dynamic_events=true` 时，先自然驾驶 4 步，再用动作前的几何信息为每辆候选车生成 `event_missions`。存在预计交叉点可选抢先、竞争或让行，跟随主车可选让行，存在前车可选减速跟驰。缺少合流位置时不开放合流触发条件。没有合适任务时继续观察，记录 `no_candidate`，不调用模型、不扣规划次数。几何关系会随时间变化，后续评分按实际观测计算。
2. Qwen 在可选组合内决定车辆、风格、任务、强度和优先级。首车 `primary_actor` 必须立即触发。若至少两辆有合适任务且有名额，必须指定另一辆受控车 `secondary_actor`。可在 `actors` 追加其他受控车或自然驾驶车，合计最多 4 辆。车号不可重复。重复选车时，同帧纠错保留合法首车 ID，收紧第二辆车的可选范围。通过校验后统一写入 `plans.jsonl` 的 `plan.actors`。
3. 车辆未触发时，允许后续就绪的独立事件先执行。需要严格依赖时可指定 `after_vehicle_id`，只能引用本计划中更早的受控车。前置事件完整执行到时长上限后才解锁，前置失效则记录 `dependency_failed`。一旦接管，当前车辆不会被其他事件抢占。切换时释放上一辆车，清零上一动作，按事件截断优势估计。
4. `dt=0.1` 秒。未填时长时默认控制 20 步，单次上限 30 步。最多等待 40 次可调度检查，下一次检查仍不满足即超时。正在控制别车或等待前置解锁期间不累计等待。每回合最多初始规划 1 次、重规划 4 次。正常情况下队列用完且距上次规划至少 50 步才重新请求。计划被跳过或最后的待执行事件失效时，将下次允许规划的时刻提前至原时刻与当前步加 10 步中的较早者。纠错请求不单独占用规划次数。

### 统计和验证

| `episodes.jsonl` 字段 | 解读 |
|---|---|
| `planning_phases`、`valid_plans`、`planned_events` | 规划阶段数、通过校验的计划数、计划中的受控事件数 |
| `interventions`、`events` | 至少有一条指令被接受的事件数及其车辆、任务、触发、起始步、时长和结束原因。跨批次仍计一次，同车新事件另计 |
| `active`、`control_s`、`coverage` | 指令被接受的步数、累计控制秒数、控制步数占回合总步数的比例 |
| `mission_coverage`、`weakness_coverage` | 分别用可评估任务、目标响应的步数除以控制步数。没有控制或未启用语义奖励时为 null。反映证据覆盖程度，不能据此推断任务成功率 |
| `idle_steps` | 各原因的空闲步数。可区分预热、无候选、等待触发、冷却和规划次数耗尽等情况 |
| `expired`、`absent`、`unavailable`、`dependency_failed`、`no_baseline`、`rejected` | 超时、车辆离开、风格设置失败、依赖失败、缺少自然基准、指令被拒绝的事件数 |

调度涉及 `traffic_ppo/scenario.py`、`events.py` 和 `interaction.py`。回合输出与模型覆盖参数位于 `train_traffic_ppo.py`。实时与回放显示见 `python_onsite/dashboard.html`、`watch_qwen.py`。网络沿用下节的 147 维语义版本，动作仍是单个 [-1, 1] 残差。已有同规格 `semantic-v1` 检查点可用 `--checkpoint 路径/last.pt` 加载。旧 144 维权重不兼容。

以下命令分别验证调度约束和真实 SUMO 数据流。离线规划不需要 Ollama，不能用于衡量模型的选车能力。

```bash
python -B -m unittest discover -s test -p 'test_traffic_dynamic.py' -v
python -B -u train_traffic_ppo.py --config examples/qwen_dynamic.json \
  --offline-planner --steps 720 --rollout-steps 256
```

## 语义奖励实验

使用 `examples/qwen_semantic.json` 开启。原 `examples/qwen_residual.json` 保留方向惩罚和 16 维条件，`examples/traffic_ppo.json` 保留原联合动作 PPO。以下命令从 `sumo_carla_cosim` 目录执行。

```bash
# 用离线任务验证 SUMO、奖励归属、看板和权重保存
python -B -u train_traffic_ppo.py --config examples/qwen_semantic.json --offline-planner --steps 320 --rollout-steps 128 --max-episode-steps 160 --dashboard

# 本地 Ollama + Qwen 实验
python -B -u train_traffic_ppo.py --config examples/qwen_semantic.json --steps 10000 --rollout-steps 256 --skip-invalid-plans --dashboard

# 单独验证任务评分、条件编码和切车
python -B -m unittest discover -s test -p "test_traffic*py" -k semantic -v
```

实时地图仍使用 [8765 端口](http://127.0.0.1:8765/)，可添加 `--realtime` 限制训练速度。右栏显示本步总奖励和加权分项。未接受 PPO 指令时隐藏该栏。使用 `python -B -u watch_qwen.py` 在 [8766 端口](http://127.0.0.1:8766/) 查看最近一次有地图记录的实验时，请核对训练目录，也可显式指定目录。

### 条件输入与兼容性

`interaction.reward_mode=semantic` 时，Qwen 获得每个候选者的当前几何证据及近期任务评分统计。估计交叉距离、前车间距和跟驰关系只帮助规划，程序不替换通过校验的 Qwen 选车结果。仅在离线规划时优先匹配有几何依据的车辆和任务。离线与在线结果应分别统计。

在原交通编码上拼接 6 维风格、5 维意图、3 维目标、强度、激活标志、上一动作、归一化基准加速度和基准有效位，共 19 维。目标按 `gap_selection`、`yield_decision`、`braking_response` 顺序独热编码。Actor 和 Critic 输入均为 64 + 64 + 19 = 147 维。动作仍为原一维残差。只用动作前信息生成观测。仿真推进后按同一个车辆 ID 计算分数，再由原 PPO 对有效步进行分段 GAE 和更新。

新策略规格为 `qwen_residual/semantic-v1`。首次训练请使用新目录，旧 144 维权重不兼容。续训或评估时使用本方案生成的 `last.pt`。SafeDreamer Stage 2 可将 `--nanhu_adversarial.scenario_config` 指向本 JSON 的绝对路径。原主车奖励和更新流程保持不变。

### 计分规则

示例权重均为实验初值，未通过真实驾驶数据标定。配置中的奖励写成加权求和如下。

```text
r = 0.30 × 双车接近度 + 0.45 × 任务评分 + 0.10 × 风格一致性
  + 0.20 × 目标响应 − 0.02 × 强度² × (u_t − u_prev)² − 0.30 × 不合理行为
```

接触奖励和 Onsite 参考偏差系数均设为 0。确认是受控车与主车接触时，风险、任务、风格和目标响应分项清零，不合理行为惩罚取满值。其他车辆的碰撞不按本车接触计分。等待或拒绝的动作不计分。车已离开观测时不推断其任务结果。

每个事件使用主车前方 30 m 参考线与背景车前向 30 m 航向射线的交点估计冲突点。排除近平行交会。有效交点在事件内保持固定，偏离估计航线时失效。使用车辆中心相对交点的位置判断谁先到达，首车到达只结算一次，同帧到达不给先后顺序奖励。另一辆车的剩余到达时间按当前速度估计，速度下限为 0.5 m/s。弯道、将要转弯和同向合流可能无法识别，结果只能作几何代理指标。

| 任务 | 得分依据 |
| --- | --- |
| 抢先通行 | 接近交点时按预计到达时差提供小幅引导，背景车先到得正分，主车先到得负分，时差至少 1 秒时取满幅 |
| 主动让行 | 交叉场景按相反的通行顺序计分。跟在主车后方时按本步净间距增长计分，间距达到 15 m 后不再奖励继续落后 |
| 竞争间隙 | 双方接近同一交点、均在移动且预计到达时间相近时得分，单纯加速不加分 |
| 减速跟驰 | 按离最近同向前车的净间距与目标间距的偏差、速度差联合评分。目标间距为 2 m 加风格时距 τ 乘车速 |

风格一致性根据实测加速度与带有该车风格的 SUMO 基准偏差计算，容差随 σ 变化。有同向前车时再与时距匹配分数取均值。不合理行为惩罚取实测急动度超过 5 m/s³、绝对加速度超过 3 m/s² 和跟车净间距不足 1 m 三种归一化超限程度的最大值，限制在 0 至 1。紧急避险也可能触发该项，需要结合日志判断。

| 目标 | 测试响应代理指标 |
| --- | --- |
| 间隙选择 | 到达时差或主车与前车的跟车时距接近 1.5 秒 |
| 让行决策 | 交会竞争时主车减速，或背景车先通过且主车仍有到达余量 |
| 制动响应 | 交会竞争时主车制动，或主车接近同向前车且出现制动 |

这些量衡量事件对目标行为的测试程度，无法单独证明主车存在缺陷或确定因果关系。对比实验应区分场景变化、输入变化与奖励变化。可在同一份语义配置的副本中逐一将 `mission_weight`、`style_weight`、`weakness_weight` 置零做消融，保持其余设置一致。

### 日志与验证

`steps.jsonl` 与 Stage 2 的 `interaction_steps.jsonl` 中，`semantic` 为原始证据与评分，`reward_terms` 为加权后的实际贡献，分项之和等于本步 `reward`。独立入口的 `summary.json` 记录 `reward_totals` 和 `semantic_coverage`。可评估步数由 `mission_available` 和 `weakness_available` 统计。不可评估时对应项为 0，分析均值时应单独过滤。几何交点的到达顺序记录数 `observed_orders` 包含同帧到达，不能当作成功次数。

本地真实 SUMO 搭配离线计划，场景 401 和 402 各跑 160 步，接受 208 条指令，优化器更新 20 次。151 步有任务评分依据，118 步有目标响应评分依据，记录 3 次交点到达顺序。加权任务贡献累计约 16.66，目标响应累计约 0.305。该短跑只验证数据流，不能推断长期效果。

## 启动和验证

以下独立命令从仓库根目录进入 `sumo_carla_cosim` 后执行。需要 Python、NumPy、PyTorch 2 和与 SUMO 匹配的 TraCI，设置 `SUMO_HOME`。本机默认 Python 3.14 缺少 NumPy，可先运行 `conda activate od`，或将 `python` 换成 `D:/anaconda3/envs/od/python.exe`。每个 `--output` 都应是新目录，省略时自动生成时间戳目录。

```powershell
Set-Location sumo_carla_cosim
python -B -m unittest discover -s test -p "test_traffic*.py" -v
python -B -m unittest discover -s test -p "test_background_driving.py" -v
python -B -m unittest discover -s test -q
```

先用有种子的离线计划检查真实 SUMO、切车、更新、保存和推理。此模式不会发起 HTTP 请求。

```powershell
python -B -u train_traffic_ppo.py --config examples/qwen_residual.json --offline-planner --steps 160 --rollout-steps 32 --max-episode-steps 130 --output runs/traffic_ppo/demo_train
python -B -u train_traffic_ppo.py --config examples/qwen_residual.json --offline-planner --checkpoint runs/traffic_ppo/demo_train/last.pt --eval --steps 80
```

正式生成使用已有本地 Ollama 服务和已安装的模型。默认请求 `127.0.0.1:11434/api/chat`，模型标签为 `qwen2.5:3b`，可在 JSON 的 `planner` 中修改。没有运行服务时，可在另一个终端执行 `ollama serve`，用 `ollama list` 核对模型名。

```powershell
python -B -u train_traffic_ppo.py --config examples/qwen_residual.json --start-scene 401 --steps 256 --rollout-steps 64 --output runs/traffic_ppo/qwen_train
python -B -u train_traffic_ppo.py --config examples/qwen_residual.json --checkpoint runs/traffic_ppo/qwen_train/last.pt --eval --steps 128
```

### 训练地图与交互事件

从 `sumo_carla_cosim` 目录启动。独立训练增加 `--dashboard` 即可使用原南湖规划看板。

```bash
python -B -u train_traffic_ppo.py --config examples/qwen_residual.json --steps 10000 --rollout-steps 256 --skip-invalid-plans --dashboard --realtime
```

训练时打开 [实时规划看板](http://127.0.0.1:8765/)。默认端口可用 `--dashboard-port 8875` 修改。远程浏览器可在本机运行 `ssh -N -L 8765:127.0.0.1:8765 用户名@训练机地址`。可选的 `--realtime` 限制每步推进速度，便于观察，去掉后按机器实际速度训练。等待模型响应时仿真时钟暂停，控制时间不增加。

- 画面默认聚焦本回合路径。切换“全图”“路径”“随车”查看环岛全貌和合流细节。蓝色为全局路径，橙色为选中局部轨迹，紫色虚线为控制跟踪路径，红色为主车和已驶轨迹。浅绿虚线为背景车预测。
- 绿色车辆为普通背景车。青色车号标识当前计划的入选车，黄色圈标识本步实际接受 PPO 指令的车辆。右侧列表给出风格、任务、触发条件、强度、等待状态、累计控制秒数与计划时长上限。结束后保留本计划内的实际起止时刻。车辆掉出当前观测范围时仍可查看事件记录。
- 按回合内仿真时间计时。控制时长等于已接受指令的步数乘以 `dt`，不计排队、等待和被拒绝的指令。触发条件在动作前的 `planning_frame` 检查，位置为动作后的 `transition_frame`。终止帧按原看板规则清除未来路径与预测。

训练结束或 Ctrl+C 后，实时看板随进程退出。若要回放，在同一目录运行以下命令，然后打开 [地图回放](http://127.0.0.1:8766/)。可拖动时间轴、切换速度或点击“选车明细”。可在命令后追加指定的训练目录。

```bash
python -B -u watch_qwen.py
```

独立残差训练开启地图后会额外记录 `dashboard_map.json`、每回合的 `dashboard_route_*.json` 和 `steps.jsonl` 中的 `display`。回放曲线最多保留 32 个采样点，实时看板使用原始曲线。场景 401 离线测试的 156 步日志约 2.2 MB，其他场景随交通密度变化。已有旧日志缺少主车世界位置和局部规划，只能使用下方简版看板。不开启 `--dashboard` 时不记录地图数据。

### 简版选车看板和中断续训

先启动独立训练，等终端打印 `run=...` 后，在相同目录的第二个终端执行下面的命令。

```bash
python -B -u watch_qwen.py
```

在训练机浏览器打开 [选车明细](http://127.0.0.1:8766/selection)。使用远程训练机时，在本机用 `ssh -N -L 8766:127.0.0.1:8766 用户名@训练机地址` 建立转发。看板只监听回环地址，默认选择最近启动的独立 Qwen 运行。可指定目录固定查看一次实验，例如 `python -B -u watch_qwen.py runs/traffic_ppo/qwen_train`。

* `plans.jsonl` 只在生成计划时追加记录。独立残差训练每步将动作前候选车的 ID、相对位置、朝向写到 `steps.jsonl` 的 `vehicles` 中，逐行刷新。看板按回合与计划编号关联两个文件。旧日志可查看控制记录，车辆位置仅有规划快照。
* 页面约每 100 毫秒读取最新完成的仿真步。红色圆圈表示该步 PPO 指令已被接受，橙色表示入选干预计划，蓝色表示入选自然驾驶，灰色表示其他候选车。主车位于坐标原点，前方朝右。车辆仅展示策略观测范围内的候选集。
* 训练比页面刷新快时，拖动时间轴或暂停后播放可以逐步看事件。历史计划下拉框显示最近 50 份静态快照，点击“回到实时”继续跟随。等待 Ollama、重置回合或训练停止时没有新仿真帧，页面会标注停留时间或结束状态。看板不会触发额外模型请求。
* 在独立残差训练循环中按一次 Ctrl+C，`summary.json` 记录 `interrupted`、本次已完成步数 `steps` 和本目录成功保存的累计步数 `checkpoint_steps`。尚无新存档时后者为 null。未完成的采样批次不写入权重。用 `--checkpoint` 继续训练会新开回合，`--steps` 表示增加的步数。以下示例从累计 2816 步再训练 7184 步。

```bash
python -B -u train_traffic_ppo.py --config examples/qwen_residual.json --checkpoint runs/traffic_ppo/20261223-142950-454474/last.pt --start-scene 410 --steps 7184 --rollout-steps 256 --skip-invalid-plans
```

### 处理 Qwen 返回的非法计划

Ollama 请求中要求 Qwen 指定首辆受控车 `primary_actor`，其 `ppo_control` 必须为 true，任务必须是主动交互。其余车辆放入 `actors`，只有一个候选名额时省略该数组。校验后将首车放回 `plan.actors` 首位，事件队列和日志仍采用下文的统一格式，也兼容旧的有效计划。模型回复缺少受控事件时不会自动改派车辆。计划通过后仍可能出现 `active=0` 的批次，例如在等待触发条件、车辆离开或事件已经结束时。

生成约束区分主动交互与自然驾驶。输出仍须通过本地校验。默认 `planner.validation_retries=2`，首次返回非法 JSON 或非法计划时，在同一帧、同一种子和候选集上最多再请求两次。纠错提示给出具体字段，建议省略时长并使用配置默认值。设置为 0 可只请求一次。纠错期间不会推进仿真或生成额外 PPO 样本。

默认严格模式下，所有尝试均无效时终止并记录错误。长时间训练可显式跳过无效计划。

```bash
python -B -u train_traffic_ppo.py --config examples/qwen_residual.json --steps 10000 --rollout-steps 256 --skip-invalid-plans
```

该选项等价于设置 `interaction.skip_invalid_plans=true`。连续无效的回复合计消耗一次规划机会，记录 `source=skipped`，车辆保持 SUMO 自然驾驶。等待原重规划间隔和次数预算允许的下次规划，或在下一回合重新规划。跳过时不下发控制，不训练该帧。Ollama 连接、超时和 HTTP 错误仍会报错。全程没有成功指令时，训练会报错。

`plans.jsonl` 中的 `request.rejected` 保存各次拒绝的序号、错误字段和回复内容 `raw_json`。修正成功的计划仍标记为 `source=ollama`。如需离线替代，单独设置 `planner.fallback=true`，结果标记为 `source=fallback`。该模式和跳过选项互斥。保持 `fallback=false` 可避免在 Qwen 实验中混入离线计划。

独立入口的 `summary.json` 中，`planning.ollama` 统计通过校验的模型计划，其中 `corrected` 为纠错后通过的数量。`skipped`、`offline` 和 `fallback` 分别统计跳过、离线和回退计划，`rejected_replies` 累计被拒绝的回复条数。重试成功也会打印原错误，便于检查训练数据质量。

在训练机上用以下命令查看拒绝原因。将路径替换为启动时打印的 `run` 目录。

```bash
python - runs/traffic_ppo/实际运行目录/plans.jsonl <<'PY'
import json, sys
for line in open(sys.argv[1], encoding="utf8"):
    row = json.loads(line)
    for attempt in (row.get("request") or {}).get("rejected", []):
        print(row["episode"], row["frame"], row.get("source"), attempt["error"], attempt["raw_json"])
PY
```

原有离散基线可在相同课程场景上运行。保持环境种子、主车策略和步数一致，并同时比较有效控制步数。

```powershell
python -B -u train_traffic_ppo.py --config examples/traffic_ppo.json --start-scene 401 --steps 256 --rollout-steps 64
```

### SafeDreamer Stage 2

在 `dreamer_huifang_10_21` 目录内执行。需按原流程准备单个本地 CARLA/SUMO 联仿进程、JAX、PyTorch、第一阶段配置和权重，以及包含非预热场景碰撞记录的训练日志。将示例路径改为实际文件，评估留出集继续单独使用。下面两条命令分别用于运行南湖回归和启动训练。

```powershell
python -B -m unittest discover -s tests -p "test_nanhu*.py" -v
python -B -u train.py --base_config /path/to/stage1/config.yaml --configs nanhu_adversarial_stage2 nanhu_qwen_residual --run.from_checkpoint /path/to/stage1/checkpoint.ckpt --nanhu_adversarial.failure_logs /path/to/stage1/episodes.jsonl --run.steps 3000 --logdir nanhu_qwen_log/
```

- 省略末尾的 `nanhu_qwen_residual` 预设且保持 `scenario_config` 为空，即使用原 GA2AD。可用 `--nanhu_adversarial.scenario_config` 指向其他配置副本。若需要离线调试 Stage 2，在副本中设置 `planner.mode=offline`。
- Stage 2 按原失败场景、固定或自适应阶段调度运行。主车的观测、动作、训练、回放、参考 KL、代价和留出集评估均沿用现有代码。PPO 阶段只训练背景车，对抗阶段使用确定性背景动作，普通交通和留出集不挂载新控制器。
- 新策略每物理帧判断事件，要求 `action_repeat=1`。旧的决策间隔和 GA2AD 激活门限仅适用于基线。Stage 2 的环境、主车动作、训练长度和更新调度由 SafeDreamer 决定，独立 JSON 中的 `environment`、`ego_speed_mps`、`steps`、`rollout_steps` 只影响独立入口。自适应调度继续复用 `ga2ad_stage2/asm.py`。
- 恢复 Stage 2 时使用 `python -B -u train.py --resume /path/to/stage2 --run.steps 10000`。保留原场景配置文件，系统核对配置、策略和调度，恢复尚未更新的样本、优化器、近期经验与 PyTorch 随机状态。外部模型服务的确定性需另行验证。

## 从一帧观测到一次更新

本节的顺序、次数、时长和等待参数以原固定队列配置为例。启用动态调度时按本文开头的规则执行。

1. 环境 reset 后读取场景、课程种子和主车参考路线。从 OpenDRIVE 有向车道图找出有多个前驱的车道入口，以路线里程标记汇合位置。所有主车和背景车历史按仿真 ID 保存，reset 时清空。
2. 默认先由 SUMO 自然驾驶 4 帧以积累历史。有候选后，Qwen 获得当前运动、最多 3 个较早的实测点、相对接近速度、3 秒匀速最小中心距、车头时距和随机性参数、合流距离、历史风格和近期结果。无车时继续等待。计划种子由配置种子、场景、仿真种子、回合号和计划序号派生，影响候选顺序和风格建议。
3. Qwen 返回单个 JSON 对象。按 `actors` 顺序执行受控事件。对所有入选车辆单独设置风格，`ppo_control=false` 的车辆和等待中的车辆由原 SUMO 跟驰。未选中的车辆沿用自身参数。最多 4 辆入选，有足够候选时至少选 2 辆，必须包含至少 1 个受控事件。事件队列耗尽或失效且距上次规划至少 100 帧时才可重规划，默认每回合最多重规划 1 次。
4. 头部事件触发后锁定车辆 ID，连续执行至持续时间上限、车辆消失、基准缺失、指令拒绝或回合结束。未触发时等待最多 `wait_steps` 帧，再检查一次并跳过超时事件。消失的候选直接跳过。已激活事件无需每帧重新满足触发条件。每个物理帧最多一辆车收到指令，事件结束时用 `setSpeed(id, -1)` 释放控制，保留风格。
5. 动作前按 ID 获取对应 token、自然驾驶估计和上一动作。PPO 采样后发出单步加速度指令，SUMO 推进，按原 ID 读取下一帧实测值和接触结果。主车控制和原全局风险评估路径不变。
6. 单独保存动作、采样前的观测、对数概率、价值、事件号、源帧和奖励。计算分段 GAE 后用共享 PPO 更新。经验记忆只给高层规划提供历史事实，不向 PPO 回放旧策略动作。

例如，以下计划在车辆 8 的事件结束后让车辆 12 等待进入合流区域。车辆 23 自始至终使用自身的 SUMO 控制。

```json
{
  "scene_id": 401, "seed": 35, "target_weakness": "gap_selection",
  "actors": [
    {"vehicle_id": 8, "style": "aggressive", "mission": "pass_first", "trigger": "immediate", "intensity": 0.8, "ppo_control": true, "duration_steps": 15},
    {"vehicle_id": 12, "style": "conservative", "mission": "yield", "trigger": "ego_entering_merge", "intensity": 0.5, "ppo_control": true, "wait_steps": 120},
    {"vehicle_id": 23, "style": "passive", "mission": "natural_driving", "trigger": "immediate", "intensity": 0, "ppo_control": false}
  ]
}
```

计划的场景 ID、计划种子必须与请求一致，车辆 ID 必须来自当前可控候选。任务包括抢先通行、让行、竞争间隙、减速跟驰和自然驾驶，对应 `pass_first`、`yield`、`compete_for_gap`、`slow_follow`、`natural_driving`。受控强度为 (0, 1]，自然驾驶为 0。持续和等待步数可省略，示例配置的默认值和上限分别为 24 与 140。目标弱点是待验证的假设。

| 触发器 | 触发条件 |
| --- | --- |
| immediate | 排到本车即激活 |
| ego_approaching_merge | 距下一个合流点 0 至 25 m |
| ego_entering_merge | 合流点前后 4 m 内 |
| ego_start_acceleration | 主车纵向加速度由低于 0.3 上穿至至少 0.3 m/s² |
| ego_braking | 主车纵向加速度不高于 −0.5 m/s² |
| close_gap | 两车中心距离不超过 15 m |

合流条件需要路网中有可识别的汇合点。路线里程取自现有主车投影，无法确定时合流事件等待或超时。以下参数是便于实验的初值，尚未通过实车数据标定。

| 风格 | 期望车头时距 τ，秒 | Krauss 随机性 σ |
| --- | ---: | ---: |
| aggressive 激进 | 0.75 | 0.15 |
| conservative 保守 | 1.60 | 0.25 |
| normal 正常 | 0.95 | 0.50 |
| hesitant 犹豫 | 1.35 | 0.80 |
| competitive 博弈 | 0.85 | 0.30 |
| passive 非主动交互 | 1.15 | 0.40 |

## PPO 状态、动作与归因

| 输入 | 默认形状 | 含义 |
| --- | --- | --- |
| tracks | [B, 7, 21, 11] | 主车和最多 6 辆背景车，0.1 s 步长覆盖 2 s，缺失历史左补零 |
| valid | [B, 7, 21] | 有效测量掩码 |
| actor_ids / actor_id / slot | [B, 6] / [B] / [B] | 当前槽位映射、真实仿真 ID、该 ID 当前的零起始槽位。按 ID 取车的编码，避免把 ID 的数字大小当作物理量 |
| context | [B, 16] | 6 维风格独热、5 维意图独热、强度、激活标志、上一步 u、自然加速度估计除以 5、基准可用标志 |
| 网络头输入 | [B, 144] | 主车和目标车各 64 维的时空编码拼接 16 维条件，actor 和 critic 共享编码器 |

每车特征依次是 `x,y,vx,vy,ax,ay,sin_yaw,cos_yaw,yaw_rate,length,width`，缩放因子为 `100,100,10,10,5,5,1,1,1,5,2`。历史统一表达在当前主车坐标系，x 向前，y 向左，速度与加速度是绝对向量分量。候选按距离排序，队列中的可见可控车辆优先保留，槽位随时可变。

连续动作仅一个标量。采样高斯隐变量 z 后取 `u = tanh(z)`，评估取均值的 tanh。训练保存 z 并计入 tanh 变换的雅可比，避免饱和时反解。令 g 为事件激活标志、λ 为计划强度。配置对应的请求加速度单位为 m/s²。

```text
Δa_PPO = 1.5 × u                                  u ∈ [-1, 1]
a_request = clip(â_SUMO + g × λ × Δa_PPO, -3, 2)
```

当 g 为 0 时直接交还 SUMO，不发送指令。缺少有效基准也跳过干预。基准采用动作前的车辆速度、允许速度、加速能力、前车和 TraCI 跟驰安全速度，取速度上界后按[本课程 Krauss 模型的随机减速规则](https://github.com/eclipse-sumo/sumo/blob/v1_24_0/src/microsim/cfmodels/MSCFModel_Krauss.cpp#L119-L140)扣除期望扰动。该值是一步估计，不能精确重建随机抽样、路口优先权或横向干扰。直接回用上一帧实测加速度会混入此前的控制量。SUMO 安全约束始终生效，实测急刹车可能超过策略请求的限幅。

默认奖励为 `0.5 × R_pair + 1.0 × contact − 0.05 × mismatch − 0.02 × change²`。R_pair 使用动作后主车与当步受控车的既有双车接近度，contact 要求环境碰撞且会话确认本车接触。mismatch 对抢先、博弈的负修正和让行、减速跟驰的正修正施加软惩罚，幅度为 λ 乘以反向修正的绝对值。change 为 λ 乘以本事件相邻两次 u 之差，首步前值为 0。该奖励只约束倾向，不能保证策略已学会完成任务。

空闲及拒绝的指令无奖励、不参与优化。事件结束、换车、丢车和真正终止时，后继价值归零。即便同一 ID 再次入选，新事件的上一动作也归零。时间截断若仍能继续同一事件，使用该车最终条件观测的价值并切断递推。批次边界仅对仍在进行的事件估值。逆序计算 GAE 时再次检查帧连续性、事件号、真实 ID 和有效掩码。

## 记录、扩展与文件位置

独立入口写出 `config.json`、`plans.jsonl`、`steps.jsonl`、`updates.jsonl` 和 `summary.json`。计划文件记录请求、验证后的计划、来源、事件号与车辆 ID 的对应关系。逐帧按 `episode + plan_index + event_id` 检查计划，按 `source_frame + actor_id` 检查奖励归属。`baseline`、`requested_acceleration`、`measured_acceleration` 分别表示估计、请求和实测。Stage 2 在训练目录写入 `plans.jsonl` 和 `interaction_steps.jsonl`。

独立训练产生的 `last.pt` 包含策略规格、权重、优化器和近期结果。续训会开启新回合，不恢复仿真器或随机数流。`--eval` 从空经验开始，不更新权重。Stage 2 使用自己的 `checkpoint.ckpt`。两套训练入口的存档用途不同。

| 文件 | 修改内容 |
| --- | --- |
| `examples/qwen_semantic.json`、`traffic_ppo/semantic.py`、`test/test_traffic_semantic.py` | 可选语义奖励、动作前几何提示、动作后事件评分和验证 |
| `python_onsite/dashboard.html`、`python_onsite/live_display.py` | 复用训练路网与规划轨迹，增加选车标记、事件计时、地图记录和回放 |
| `watch_qwen.py`、`test/test_watch_qwen.py` | 本地实时看板、历史计划、按步回放和跨回合匹配测试 |
| `examples/qwen_residual.json`、`train_traffic_ppo.py` | 独立开关、配置、训练、推理和日志。可通过 `main(argv, ego_reference=fn)` 注入 Onsite 主车参考策略，fn 接收当前观测和 info，返回单元素归一化目标速度动作 |
| `traffic_ppo/scenario.py` | 复用 `label_traffic.chat`，生成提示、JSON Schema 并验证模型结果。对最近请求调用 `planner.sft_example(reviewed_plan)` 得到经核验的消息对，未进行 SFT 训练 |
| `traffic_ppo/events.py`、`interaction.py` | 合流识别、事件排队、身份锁定、奖励和经验汇总。`build_interaction` 可注入实现 `recall(scene_id)/record(outcome)/save()/load(data)` 的记忆对象，默认保留最近 6 个有计划回合。另可用 `reference_policy(frame, actor)` 提供单车参考加速度并设置 `reference_weight`，默认权重为 0 |
| `traffic_ppo/history.py`、`network.py`、`ppo.py`、`residual.py` | 保留计划车辆，共用原时空编码与 PPO 优化循环，增加条件化连续策略与分段 GAE。`select_many` 支持多车批量推理，当前调度与采样仍每帧一辆 |
| `python_onsite/rl_env.py`、`background_driving.py`、`sumo_session.py`、`simulation_session.py` | 可选回调、SUMO 车辆归属校验、单车风格、基准估计与释放 |
| `../dreamer_huifang_10_21/configs.yaml`、`embodied/run/nanhu_adversarial.py` | Stage 2 预设、背景策略选择、阶段更新与断点恢复 |
| `test/test_traffic_scenario.py`、`test_traffic_residual.py`、`test_traffic_interaction.py`、`test_background_driving.py`、主车项目的 `tests/test_nanhu_adversarial_run.py` | HTTP 模拟服务、校验、换车与截断、真实 SUMO、原算法回归及 Stage 2 续训 |

## 本机验证记录

本次在 CPU 上用离线计划和真实 SUMO 跑了 160 步，覆盖场景 401 和 402。共接受 124 条指令，优化器更新 20 次，未发生主车碰撞。场景 401 在源帧 4 和 104 各规划一次，第一轮依次控制 8、19、6 号车。核查所有有效帧，车辆 ID、残差限幅和上一动作均与事件记录一致。加载权重评估 36 步未更新参数，另一次续训 16 步执行 4 次优化并读回近期结果。

地图回放验证使用场景 401 的真实 SUMO 和离线计划。156 步内生成两次计划，124 步接受 PPO 控制。联仿测试套件共 290 项，其中 2 项 Gymnasium 测试在装有该依赖的另一环境补跑通过。另有 2 项 Stage 2 调度与断点测试通过。本地 HTTP 模拟服务测试了 Ollama 请求到真实 SUMO 的链路。尚未验证真实 Qwen 的计划质量、CARLA 与 JAX 联训或长期收敛。上述短跑仅用于验证实现。
