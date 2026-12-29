# 南湖背景车时序 PPO 基线

多车事件编排和一维连续动作的使用方法见[Qwen 与残差 PPO](qwen_residual.md)。下文记录原离散基线。

本次工作区及 Git 历史中未找到 `CODEX_TASK.md`。以下接口、维数和验收记录依据用户列出的 M0–M2、现有仿真代码和实际运行结果整理。算法入口独立，训练不加载 Qwen、JAX、GA2AD 或主车 checkpoint。

## M0 源码与复用路径

| 位置 | 原有行为和复用方式 |
| --- | --- |
| `dreamer_huifang_10_21/embodied/envs/sumoenv.py` | 早期十字路口 TraCI 接口，包含 PET、矩形碰撞和主车状态编码。它与南湖的坐标和 reset 接口不同。 |
| `dreamer_huifang_10_21/embodied/envs/nanhu_cosim.py`、`embodied/run/nanhu_adversarial.py` | 原 Stage 2 通过 prepare_stage2_episode 注入背景车控制器，按失败日志重置场景，支持固定或自适应阶段切换。依赖第一轮主车权重。 |
| `dreamer_huifang_10_21/embodied/envs/nanhu_adversary.py` | 旧适配器用 1 + 6×8 的单帧状态，按近距离风险门控控制。新策略沿用 6 辆候选、4 个加速度档位、按 ID 归因和逐帧回调。未更改旧网络或存档。 |
| `dreamer_huifang_10_21/train_nanhu_sb3.py`、`rl_upstream/` | SB3 入口训练主车目标速度。其单一主车动作空间无法直接表示条件选车动作。 |
| `python_onsite/rl_env.py`、`rl_features.py` | NanhuCosimEnv 管理课程、控制器、每帧推进和终止条件。主车观测仍为 state[31]、route[32]，输入为一个归一化速度动作。新策略直接读取 SimulationFrame，避免从压平状态猜测 ID。 |
| `python_onsite/simulation_session.py`、`carla_scene.py` | CARLA 的主车读取物理状态，镜像背景车从 TraCI 获取速度和加速度。仅 SUMO 持有的镜像可选。保留原 command_background_acceleration、background_contact 和终帧传感器确认。 |
| `python_onsite/sumo_session.py` | 新 sumo 后端将原自行车动力学的主车中心转换为 SUMO 前保险杠位置，镜像到车流中。背景车由 SUMO 单独积分，回读位置、航向、速度和实测加速度。用车身有向包围盒重叠判定主车接触。 |
| `python_onsite/trajectory_risk.py`、`risk_prediction.py`、`risk_cost.py` | 现有控制器先预测主车轨迹及全部可见车辆，再计算全场景 cost。保留原风险和 TTC 逻辑。新策略的动作后双车奖励单独计算。 |

每个物理帧依次执行主车控制和原有风险评估、`before_step` 选择车辆及加速度、`session.advance`、主车观测与终止判断、`after_step` 读取下一帧。`finish` 使用环境返回的 terminal 和 truncated 构造 PPO 样本。默认主车以 5.2 m/s 为目标，由原 OnsiteController 跟踪路线，实际速度由控制器和动力学决定。新算法没有加入地图编码、多项式规划或流匹配。

### 课程数据与旧入口

根目录 `nanhu_map` 与内置课程 manifest 记录的地图不同。保留原目录，另从本机 `driveverse-main/nanhu_map` 取回 SHA-256 均完全匹配的 XODR 和 SUMO 路网。内置课程使用 `scenarios/nanhu_course_map`，校验逻辑不变。TraCI 启动前把临时 sumocfg 绑定到同一份已校验路网。自定义请求仍默认使用根目录地图，显式 map_dir 保持优先。旧版几何测试固定使用与其道路锚点一致的地图，未放宽断言。

原工程缺少 `configs.yaml` 指向的 `ga2ad_stage2`。从本机已有 `MoMingQimio-GA2AD-c3c420a` 恢复原版 PPO.py 和 asm.py，沿用原动态加载入口。旧训练继续使用 `train.py` 或 `train_nanhu_sb3.py`，无需启用新策略。

## M1 观测和网络

默认 dt 为 0.1 s，当前帧加前 20 帧覆盖 2 s，按时间从早到晚排列。每帧缓存所有可见车辆的数值副本，按当前可控车到主车的距离和 ID 选取最近 K 辆，再按 ID 回查各帧。首帧历史左补零，缺失帧单独屏蔽，重置清空缓存。航向为右手系逆时针正方向，全部历史投影到**当前**主车坐标，x 向前，y 向左。速度和加速度为绝对向量在该坐标系的分量。背景车加速度只使用已有纵向分量。

| 张量 | 默认维度 | 说明 |
| --- | --- | --- |
| tracks | [B,7,21,11] | 第 0 行主车，第 1 至 6 行背景车 |
| valid / actor_ids | [B,7,21] / [B,6] | True 为有效测量，ID 仅用于映射，填充值为 −1 |
| 时序输入 / 各车最后有效时刻 | [7B,21,64] / [B,7,64] | 线性投影、学习式时间位置编码、2 层 4 头 Transformer |
| Cross-Attention | [B,1,64] | 主车为 Query，候选背景车为 Key 和 Value，空场景上下文置零 |
| Self-Attention | [B,7,64] | 主车和背景车共同编码，屏蔽无效车辆 |
| 选车 / 条件加速度 / 价值 | [B,6] / [B,6,4] / [B] | 共享特征，逐车输出条件动作分数 |
| 联合分布 / 采样索引 | [B,25] / [B] | 前 24 项按 4×slot + level 编号，第 25 项只在无候选时可选 |

特征顺序为 `x,y,vx,vy,ax,ay,sin_yaw,cos_yaw,yaw_rate,length,width`。输入采用米、秒、弧度，依次除以 `[100,100,10,10,5,5,1,1,1,5,2]`。不将原始 ID、未来状态、奖励或教师输出送入网络。

## M2 训练与验证

选车和加速度使用条件联合分布，`log π(i,j)=log π(i)+log π(j|i)`。PPO 的概率比和熵均基于同一联合分布。档位为 −1.5、−0.5、+0.5、+1.0 m/s²，保持一个物理步。SUMO 保留背景车速度和跟车约束，active 仅表示指令被接口接受。无候选或指令被拒绝时奖励为零，保留时间轴，跳过该步的优化。

奖励为 `0.5 × pair_risk + 20 × contact`。从动作后状态出发，以 0.5 s 间隔在 0 到 2 s 采样已有 CTRA 外推。预测包围盒重叠时 pair_risk 为 1，否则为 `exp(−最小六点距离/10 m)`。只有下一帧实际碰撞并且会话确认所选车辆发生接触，contact 才为 1。日志的 trajectory_risk 对应动作前的原始规划帧。SUMO 自身的间距警告单独保留，不能直接计为接触。

使用 GAE 和裁剪 PPO。真正终止时 bootstrap 为零，超时截断用最后观测估值，两者均切断跨回合递推。采样批结束且回合未结束时也用下一状态估值。每次更新后清空批次。`--checkpoint` 恢复模型和优化器后开启新回合，未保存仿真器状态和随机数流。`--eval` 只加载模型并取联合分布最大项。

### 运行

从项目根目录进入 `sumo_carla_cosim`。需要 NumPy、PyTorch 2.x、SUMO 和匹配的 TraCI 工具。设置 SUMO_HOME 到 SUMO 安装目录。实测 Windows 下 Python 3.11、PyTorch 2.0.0、NumPy 1.26.4、SUMO 1.24.0。默认 CPU。每次指定新的输出目录，省略 `--output` 时自动生成时间戳目录。

```bash
cd sumo_carla_cosim
python -u train_traffic_ppo.py --config examples/traffic_ppo.json --steps 512 --rollout-steps 128 --output runs/traffic_ppo/train01
python -u train_traffic_ppo.py --config examples/traffic_ppo.json --steps 100000 --device cuda
python -u train_traffic_ppo.py --config examples/traffic_ppo.json --checkpoint runs/traffic_ppo/train01/last.pt --eval --start-scene 401 --steps 128 --max-episode-steps 64 --export-scenes-every 10 --output runs/traffic_ppo/eval01
python -m unittest discover -s test -v
```

默认从有车流的课程 241 开始。`--backend carla` 可切换至原联仿会话，需要匹配的 CARLA 服务和客户端。每次输出配置、steps.jsonl、updates.jsonl、summary.json。训练完成有效更新时才写 last.pt。未验证 CARLA、GPU 训练或长期收敛。

### 独立的教师试标

在 `sumo_carla_cosim` 目录运行。随源码提供的 `scenes.jsonl` 是从场景 401 至 403 导出的 15 条试标样本。旧版整包解压后，若当前目录没有该文件，可直接执行下方命令。输入路径相对当前工作目录解析，输出文件必须使用新文件名。

```bash
python3 label_traffic.py runs/traffic_ppo/challenge/scenes.jsonl labels.jsonl --model qwen2.5:3b --style "保守且倾向主动让行" --limit 5
```

`--export-scenes-every 10` 每隔 10 帧保存动作前有车的场景。将 `label_traffic.py` 和 `scenes.jsonl` 放到运行 Ollama 的 Ubuntu 主机即可试标。脚本只依赖 Python 标准库，按 [Ollama 结构化输出接口](https://docs.ollama.com/capabilities/structured-outputs) 调用本机 `/api/chat`。

```bash
python3 label_traffic.py scenes.jsonl labels.jsonl --model qwen2.5:3b --style "保守且倾向主动让行" --limit 5
```

只接受单个 JSON 对象，vehicle_id 须为本帧实际候选整数 ID，type_id 为 0 追尾、1 侧向、2 切入、3 对向之一，reason 非空。异常记录到 error 字段并返回非零退出码。没有地图或车道许可输入，标签只表示模型判断的潜在冲突。已测试本地 HTTP 协议和格式校验，未连接实际 Qwen，也未把标签用于策略更新。

### 复核 Qwen 试标结果

Ubuntu 上首批 5 条均来自场景 401，帧号为 0、10、20、30、40。JSON 结构全部通过，5 条均存在需要复核的运动描述或类型。用户提供的反序实测中，模型和风格为 qwen2.5:3b 和“保守且倾向主动让行”。下表各项为车辆 ID / 冲突类型 ID。

| 帧 | 正序 | 反序 |
| --- | --- | --- |
| 0 | 8 / 1 | 7 / 1 |
| 10 | 8 / 1 | 7 / 1 |
| 20 | 19 / 1 | 7 / 1 |
| 30 | 19 / 1 | 7 / 1 |
| 40 | 19 / 0 | 14 / 1 |

正反两轮首项命中各 5/5。选车一致 0/5，冲突类型一致 4/5，车辆和类型同时一致 0/5。反序时保留了原 JSON Schema 的 ID 枚举顺序。该现象说明这组指令在该场景下对顺序敏感。五帧来自同一段轨迹，不能当成五个独立场景。类型相同但车辆不同也不能算作标注正确。

```bash
python3 audit_traffic.py labels.jsonl review.jsonl
python3 audit_traffic.py labels.jsonl order_check.jsonl --reverse
```

第一条离线执行。第二条使用原模型名和风格调用本机 Ollama，保留 JSON Schema 的 ID 枚举顺序，只反转提示词内的候选列表。输出路径必须为新文件。统计量 valid 指格式及 ID 通过，review 指需要复核的数量，first_choices 指原标签选首项次数。反序成功的样本数为 compared，same_vehicle 与 same_type 分别统计车辆和类型保持不变的次数，first_after_reverse 统计改序后选择新首项的次数。实际对照结果以 Ubuntu 复测为准。

front 以车头方向余弦大于 0.99、正前方且车宽投影相交为筛选条件，取最近的一辆，不能证明同车道。ttc_s 仅按当前纵向净间距和闭合速度估算，非闭合时留空。flags 标记侧向运动证据不足、横向分离、类型与文字冲突等疑点。方向词是简单文本匹配，可能误报。工具不会改写原始结果或把复核标记用作 PPO 奖励。

### 逐车评分对照

保持原多车脚本可用。新入口只依赖 Python 标准库及同目录的 label_traffic.py 和 audit_traffic.py，读取动作前的 scenes.jsonl。解压试验包后在其目录运行以下命令，输出路径须为新文件。

```bash
python3 score_traffic.py scenes.jsonl scores.jsonl --limit 5 --check-order
```

默认沿用上述模型和风格，可用 `--style`、`--model` 修改。每次请求仅发送主车与一辆背景车的当前运动信息。提示词不带 ID 或候选索引。程序计算相对方位、横向相对速度和纵向闭合速度。仅在车头方向余弦大于 0.99、横向车宽投影相交且正在纵向闭合时提供匀速纵向 TTC。正向 26 次，开启反序复测后共 52 次独立调用。反序时按相反顺序重新调用，不复用前一轮回答。这个实验能检验请求次序对逐车评分的影响，不能单独证明模型已理解整场交通关系。

priority 取 0 至 3，0 分对应 type_id=-1，表示证据不足。正反两轮逐车结果保存在 forward.scores 和 reverse.scores。全部零分记为 abstain，最高分并列记为 tie，运动学或文本核查有疑点记为 review，正反两轮选车或类型不同记为 unstable，请求或格式异常记为 error。只有唯一正分最高、通过核查且复测选择一致时才保留 candidate 的 label。未启用复测时仅核查单次结果。候选仅供人工复核，未加入 PPO 训练。比较实验同时报告候选覆盖率和各项未通过数量，避免把两轮都弃选算成成功。

### 本次运行记录

- 仿真目录下运行 `python -m unittest discover -s test -q`，Python 3.9.18、PyTorch 2.6.0 CPU、Gymnasium 0.28.1 环境中 247 项全部通过。在 `dreamer_huifang_10_21` 运行 `python -m unittest discover -s tests -p 'test_nanhu_advers*.py' -v`，4 项通过，含原 GA2AD 训练和存档恢复测试。旧训练测试使用替代仿真会话。
- 本次存档包含 181,638 个模型参数，检查全部有限。以下两个输出目录位于本地工作区，已在 Git 中忽略。评估目录内的 `qwen_trial.zip` 只包含离线脚本和场景数据，可解压到 Ubuntu 运行上面的试标命令。
- `runs/traffic_ppo/baseline` 训练 512 步，4 批共 32 次优化，512 条指令被接受，324 条实测加速度与请求相差小于 0.0001 m/s²。24 个联合动作均被采样，场景 241 第 352 步到达终点，场景 242 运行 160 步。独立复跑逐帧日志一致。
- `runs/traffic_ppo/challenge` 加载训练权重后评估 128 步，场景 401 至 403，1 次环境碰撞，0 次可归因于当前所选车的接触，1 次时间截断，导出 15 条可试标场景。该短跑用于确认闭环、时序和归因，不能据此判断模型效果。

## 文件清单

以下路径相对 `sumo_carla_cosim/`，单独注明项目根目录的除外。

| 位置 | 文件 |
| --- | --- |
| 项目根目录 | `.gitignore`、`ga2ad_stage2/PPO.py`、`ga2ad_stage2/asm.py` |
| 独立入口、试标样本与说明 | `train_traffic_ppo.py`、`label_traffic.py`、`audit_traffic.py`、`score_traffic.py`、`scenes.jsonl`、`docs/traffic_ppo.md` |
| examples/ | `traffic_ppo.json`、`nanhu_rl_env.json` |
| traffic_ppo/ | `__init__.py`、`history.py`、`network.py`、`controller.py`、`ppo.py` |
| python_onsite/ | `rl_config.py`、`rl_env.py`、`simulation_session.py`、`sumo_inputs.py`、`sumo_session.py` |
| scenarios/nanhu_course_map/ | `.gitattributes`、`carla_huandao_map1.xodr`、`nanhu.net.xml` |
| test/ 新增 | `test_sumo_background.py`、`test_traffic_history.py`、`test_traffic_network.py`、`test_traffic_ppo.py`、`test_traffic_training.py`、`test_traffic_teacher.py`、`test_traffic_audit.py`、`test_traffic_scoring.py` |
| test/ 地图路径校正 | `test_curriculum.py`、`test_global_planner.py`、`test_road_map.py` |
