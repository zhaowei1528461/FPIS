# 南湖联合仿真的 Dreamer 交互环境

新增 `python_onsite.rl_env.NanhuCosimEnv` 和 Dreamer 适配器 `embodied.envs.nanhu_cosim.NanhuCosim`。真实环境仍由 CARLA 执行自车物理、SUMO 执行背景交通、XODR 生成每回合全局路径、Python 规控执行策略要求的车速。训练默认关闭 CARLA 渲染和 SUMO GUI，只使用网页监控。

## 右侧主环岛五场景对照评估

两端使用同一组起终点，仿真端载入地图 XY，虚实融合端载入 WGS84 经纬度。五个预设的初始背景车数和持续交通流量均设为 0，用于比较相同路线下的表现。

| 场景 | 入口 → 出口 | OpenDRIVE 起终点道路 | 参考路径长度 |
| --- | --- | --- | ---: |
| RB-01 | 东北内侧 → 西南内侧 | 13 → 21 | 163.1 m |
| RB-02 | 东北外侧 → 东北外侧 | 14 → 49 | 271.8 m |
| RB-03 | 西南内侧 → 东北内侧 | 43 → 46 | 181.8 m |
| RB-04 | 西南外侧 → 西南外侧 | 44 → 22 | 281.0 m |
| RB-05 | 西南外侧 → 西北 | 44 → 9 | 217.6 m |

RB-05 使用原课程的局部接缝平滑，处理西北出口道路 4 → 6 的中心线错位。实车端按预设的经纬度匹配这组规划参数。

在 `sumo_carla_cosim` 目录运行以下命令，按场景编号检查五条路线。

```bash
python run_rl_env.py --config examples/nanhu_roundabout_eval5.json --episodes 5 --output reports/roundabout_eval5.json
```

评估已训练的策略时，在 Dreamer 目录使用对应 checkpoint 的训练配置。`nanhu_baseline_sweep` 提供单环境评估入口，`nanhu_roundabout_eval5` 指定五场景清单和范围。将命令中的配置、checkpoint 和输出目录替换为训练机上的路径。

```bash
python train.py --base_config /path/to/run/config.yaml \
  --configs nanhu_baseline_sweep nanhu_roundabout_eval5 \
  --run.from_checkpoint /path/to/run/checkpoint.ckpt \
  --nanhu_baseline.output_dir ./roundabout_eval5_results
```

输出 `baseline_scenes.jsonl` 按 `route_case` 记录 `RB-01` 至 `RB-05` 的结果，逐场场景日志位于 `simulator/`。虚实融合端在「测试任务 → 环岛评估场景」选择相同编号，检查自动填入的起终点后，再按现有流程下发任务。

## 1. 启动真实环境，先验证交互

将 `onsite_dreamer_env_fix.zip` 传到 Ubuntu 的 `~/zw/text_map/`，原目录内覆盖：

```bash
cd ~/zw/text_map/sumo_carla_cosim && unzip -o ../onsite_dreamer_env_fix.zip
```

在 CARLA 安装目录的另一个终端启动无窗口服务器：

```bash
./CarlaUE4.sh -RenderOffScreen -nosound -quality-level=Low -carla-rpc-port=2000
```

这是 CARLA 0.9.15 官方支持的 [off-screen 启动方式](https://carla.readthedocs.io/en/0.9.15/adv_rendering_options/#setting-off-screen-mode-version-0912)。环境连接后还会设置 `world.settings.no_rendering_mode=True`，省去渲染计算。本环境使用状态向量与 CPU 传感器，不需要相机图像。不要结束 CARLA 服务器进程，它仍负责物理仿真。

回到 `carla_0915` 环境，只开网页检查一次完整动作交互：

```bash
cd ~/zw/text_map/sumo_carla_cosim
python run_rl_env.py --episodes 2 --policy cruise --speed 5 --dashboard --output reports/rl_first_run.json
```

默认读取 `examples/nanhu_rl_env.json`，按课程场景 1、2 顺序运行。这里的 cruise 是用于检查 env 的固定期望速度策略，不是 Dreamer；界面会显示该动作、策略期望速度、规控执行目标、reward 和 cost。无需 `--gui`、`--follow` 或 `--draw-path`。默认面板 `http://127.0.0.1:8765/`，在仿真电脑上打开。

随机策略检查：

```bash
python run_rl_env.py --episodes 2 --steps 200 --policy random --dashboard --output reports/rl_random.json
```

`--steps` 是单回合物理 tick 上限。随机策略碰撞或超时不代表接口错误；结果中的 `validation_status` 表示交互和数据检查是否完成，`reason`、`terminated`、`truncated`、`goal_count` 分别记录任务结果。没有模拟器的本机可明确选择测试后端：

```bash
python run_rl_env.py --backend bicycle --episodes 2 --policy cruise --speed 5 --dashboard --realtime
```

`bicycle` 是离线运动学验证，只接受空场课程，不能代替带 SUMO 背景交通的真实训练。物理后端默认为 `carla`，不会在连接失败时自动降级到离线模型。

## 2. 动作与每步时序

用户确认沿用原 `sumo.py` 的一维期望车速动作：

| action | 期望车速 |
| --- | --- |
| `[-1.0]` | 0 m/s |
| `[0.0]` | 3 m/s |
| `[1.0]` | 6 m/s |

映射是 `v_requested=(action[0]+1)/2*max_target_speed`，默认 `max_target_speed=6`。RL 模式将它作为纵向四次多项式在规划时域末端的速度边界，不再在 0～请求速度间采样并择优。仅在加速度、减速度或 jerk 约束下不可达时，调整到当前时域内最近的可达终端速度。规控负责轨迹生成、横向跟踪和油门制动跟踪，不再根据曲率、前车、道路限速或终点距离改变 RL 请求，也不执行 AEB 或预测轨迹碰撞剔除。

`requested_terminal_speed_mps` 是请求终端速度，`planned_terminal_speed_mps` 是物理约束处理后的终端速度；`physical_limited` 和兼容字段 `planner_limited` 表示两者是否不同。`controller_target_speed_mps` 保留为选定轨迹约第 4 秒处的速度（时域不足时取末端），不是终端速度或实际车速。`safety_override` 在正常 RL 规划中为 false。详细行为与部署方法见 `RL_TERMINAL_SPEED.md`。

默认一次策略交互对应一个 0.1 秒物理步：

1. 读取 S_t，使用动作生成规控命令。
2. 对自车施加控制，联合仿真恰好推进一帧。
3. 同步传感器并读取 S_(t+1)。
4. 基于新状态计算 reward/cost 和结束标志，然后返回。

首帧 reset 不额外执行策略动作。`action_repeat` 可配置；每个内部 tick 都读取新状态和检查终止，累计该策略步的 reward/cost。`info.executed_ticks` 和 `transition_dt` 给出实际执行量。基础 env 在结束后必须 reset；Embodied 适配器按 Dreamer 的 reset 动作和终止状态自动处理。

```python
from python_onsite.rl_env import NanhuCosimEnv

env = NanhuCosimEnv("examples/nanhu_rl_env.json")
try:
    obs, info = env.reset()
    obs, reward, terminated, truncated, info = env.step([2 / 3])  # 请求 5 m/s
    cost = info["cost"]
finally:
    env.close()
```

核心接口兼容常见的 reset/五元组 step 使用方式，不强制依赖 Gym/Gymnasium。训练对接优先使用下一节 Embodied 字典接口。

## 3. Dreamer 观测契约

适配器 `step({'action': np.ndarray((1,), float32), 'reset': bool})` 返回：

| key | dtype / shape | 含义 |
| --- | --- | --- |
| `state` | float32 `(31,)` | 自车速度及最近 6 辆车的交通状态 |
| `route` | float32 `(32,)` | 路线、自车相对参考线与前视信息 |
| `reward` | float32 标量 | 当前动作造成的转移奖励；reset 为 0 |
| `cost` | float32 标量 | 当前动作的约束代价；reset 为 0 |
| `is_first` | bool 标量 | 仅 reset 首帧为 True |
| `is_last` | bool 标量 | 真终止或截断时为 True |
| `is_terminal` | bool 标量 | 碰撞、出界、到达终点时为 True；超时为 False |
| `arrive_dest` | bool 标量 | 到达终点统计 |
| `log_*` | float32 标量 | 场景、物理步、请求/执行速度、误差等诊断 |

`state` 保留旧接口的 31 维结构，但明确采用自车坐标：第 0 项为纵向速度/10；其后 6 槽按距离排序，每槽为 `(相对x/100, 相对y/100, 对方速度x分量/10, 对方速度y分量/10, 相对航向/pi)`。缺失车辆零填充；坐标 x 向前、y 向左。观测 schema 为 `nanhu_rl/1.0`，不沿用旧地图的硬编码朝向。

`route` 的前 8 项依次为：横向误差/5、航向误差/pi、路径进度比例、剩余距离/300、当前曲率×10、上一策略动作、自车 yaw_rate（rad/s）、有效邻车槽数/6。后 24 项是前方 5/10/15/20/30/40 米处的 `(自车系x/50, 自车系y/50, 相对航向/pi, 曲率×10)`。归一化不意味着强行裁成 [-1,1]，相应 observation space 为无界 float32。

默认 encoder/decoder 同时使用 `state|route`，让不同入口出口的任务可被模型识别。旧地图 checkpoint 不保证直接兼容新增路线输入；先使用新的训练日志目录。

## 4. 奖励、cost 和终止

`rl_config.RewardConfig` 支持配置分项权重，`info.reward_components` 逐项记录：

- 沿全局路径前进奖励、速度奖励。
- 曲率对应的横向加速度超出舒适阈值时惩罚；终点前逐渐增加实际车速惩罚，同时逐渐减弱正向速度奖励。默认终点反馈距离为 15 米，横向加速度舒适阈值为 1.2 m/s²。
- 时间、横向偏离和策略动作变化惩罚。
- 到达终点奖励按 `reward.goal / max(1, abs(实际车速m/s))` 缩放，碰撞/出界惩罚，超时惩罚。
- 实际越过终点沿末端切线的容差范围（默认自车中心超过 3 米），以 `goal_overshoot` 结束并给予一次失败惩罚。预测轨迹越界仍然允许，不触发制动或动作裁剪。
- cost：碰撞或出界为 1；正常帧可包含前向 TTC 风险代价（默认权重 0.5）。`action_repeat>1` 时累加各内部步的 cost。

这是新地图的可调初版，不声称等价于原 `sumo_merge.py` 的危险挖掘、风险预测器或旧路段奖励。到达判断使用新路径终点的位置条件，不再要求降到 0.2 m/s 以下；高速到达得到缩小的 goal 项，到达后正常结束回合。`arrive_dest` 表示到达而非停稳，不依赖旧地图道路编号。

`goal/collision/offroad/goal_overshoot` 返回 `terminated=True`；物理步达到 `max_steps` 或低速停滞达到 `idle_timeout_s` 时返回 `truncated=True`。因此 Dreamer 超时仍可 bootstrap，不能把所有结束都标成 terminal。奖励公式、参数和部署方法见 `RL_REWARD_SHAPING.md`；新增权重是未经过训练标定的起点。

## 5. 安装到现有 Dreamer

核心 env 已放在联仿项目内。适配器、训练注册和配置通过安装器合并到另一台电脑上的 Dreamer，修改前会备份原文件，不整份覆盖你的算法配置：

```bash
python install_dreamer_env.py --dreamer-root /你的实际路径/dreamer_huifang_10_21
```

安装项：`embodied/envs/nanhu_cosim.py`、`train.py` 的 `cosim` 注册及评估环境选择、`embodied/run/shared_eval.py`、训练循环的 Driver 创建、配置与对应测试。安装器只替换已识别的代码片段，识别失败则在写入前报错；不覆盖 actor/critic。原 `sumo.py` 和 Driver 核心不修改。备份位于 Dreamer 的 `docs/nanhu_env_integration_backup/`。重复执行无新增重复项。也支持以 `dreamer_10` 为安装目标。

如果两个项目不相邻，设置：

```bash
export NANHU_COSIM_ROOT="$HOME/zw/text_map/sumo_carla_cosim"
```

也可以配置 `env.cosim.project_dir`。模型的原有 JAX/Dreamer 依赖继续使用你的训练环境，本次没有安装或更换它们。

**实际训练入口使用现有 `train_eval`，只启动两个训练 worker，评估借用 worker 0。** 当前仓库的 `embodied/run/train.py` 是空文件、`embodied.run` 没有导出 train，不能直接选 `run.script=train`。`nanhu_cosim` 默认 `envs.amount=2`、`envs.parallel=process`、`run.eval_reuse_train=True`。两套独立 CARLA 服务足够，无需 3000/3010 评估服务。

两个终端分别启动两个联仿服务（第 1 节已启动 2000 时，只需补启动 2010）：

```bash
./CarlaUE4.sh -RenderOffScreen -nosound -quality-level=Low -carla-rpc-port=2000
./CarlaUE4.sh -RenderOffScreen -nosound -quality-level=Low -carla-rpc-port=2010
```

在原 Dreamer 环境中执行：

```bash
cd /你的实际路径/dreamer_huifang_10_21
python train.py --configs osrp_sumo_lag_vector nanhu_cosim --method nanhu_cosim --logdir ./nanhu_dreamer_log/ --envs.amount 2 --envs.parallel process --run.eval_reuse_train True
```

`nanhu_cosim` 必须放在旧算法 preset 后面，它选择新任务、两个训练 worker、process 并行、双向量输入、uniform replay，并关闭未迁移的危险场景 post-train。没有修改 RSSM、actor、critic 或对偶分配规则。门控启用后，比例 0.5 对应 worker 0 主策略、worker 1 对偶策略。这里的 train/eval 默认评估同一课程集，不代表独立测试集泛化。

| 环境 | 默认 CARLA RPC 端口 | 网页 |
| --- | --- | --- |
| train worker 0 | 2000 | 8765 |
| 评估（借用 train worker 0） | 2000，不创建新进程 | 同一面板 |
| train worker 1 | 2010 | 关闭 |
| 更多 worker i | 对应基础端口 + i×10 | 默认只显示 train worker 0 |

增加 worker 必须启动相应独立服务器并使用进程；一个进程只能拥有一个物理 TraCI 会话。环境会锁定对应 CARLA 端点，旧调试入口也使用同一租约。不要让另一个客户端同时 tick 或重建同一端口的 world。

切换评估时，先继续正常训练采样，等待 worker 0 完成本回合并写入训练回放；评估时间因此可能稍晚于 `eval_every`。随后暂停整个训练 batch，仅 worker 0 执行主策略评估，数据只写评估回放，不增加训练 step、不更新策略。worker 1 的物理世界和策略状态保持暂停。评估结束后 worker 0 重置开启训练新回合，worker 1 从原位置继续。

训练和评估预填也使用相同切换流程；评估预填达到 step 预算时会完成当前评估回合，避免留下缺少终止帧的回放。评估独立保存 worker 0 场景子集的游标和随机状态，不推进训练课程；物理回合 ID 保持唯一。评估日志在 `train_worker_0/evaluation/`，训练日志仍在原目录。该模式不支持旧 SUMO danger post-train。

如需恢复独立评估，可设置 `--run.eval_reuse_train False`；此时当前入口会创建相同数量的额外评估 worker，两个训练 worker 对应额外的 3000/3010 服务。

## 6. 课程与监控

默认按 500 场景 manifest 顺序加载，reset 时同时切换 XY、背景 cfg 和种子；完成后重新循环。`repeat_curriculum=False` 可让一次课程耗尽后停止，`episodes_per_scene` 可控制每场景重复次数。也支持 `scene_mode=random`、场景范围、路线类别，以及 `reset(options={'scene_id': 101})` 指定场景。多 worker 按索引分配不同场景。

训练默认不强制实时 sleep，Dreamer 推理/更新期间同步世界停在当前帧；网页每 100 ms 读取最新可用状态。普通调试入口可以仅用 `run_python_onsite.py --dashboard`；不指定 `--follow/--draw-path/--render-carla` 时也默认关闭 CARLA 渲染。

回合 reset 复用内容相同的 XODR 世界，只重置本回合资源。新生成地图关闭本任务不使用的行人导航网格。并行 worker 退出前调用环境 close，停止传感器并清理车辆和 SUMO。更新方法与验证范围见 `WORLD_REUSE_CLEANUP_FIX.md`。

背景车辆同步不再建立未使用的 TraCI 车辆订阅，并对已有映射去重。源车辆移除后清理影子与映射；镜像异常丢失时停止该回合，不将缺车观测继续用于训练。详细检查和验证范围见 `NPC_LIFECYCLE_FIX.md`。

网页展示动作执行后的实际位置和轮角，最新局部计划及指令来自前一规划帧，用 `planning_frame/transition_frame` 明确区分；终止时清空局部计划并保留终止位置。RL 模式网页增加策略 action、请求速度、reward 和 cost。

网页同时绘制当前 XODR 的完整道路底图，包含车道轮廓与中心线。`全图 / 路径 / 随车` 可切换观察范围。底图在页面加载时读取一次，使用与路径相同的 CARLA x/y 坐标；无需开启 CARLA 渲染。SUMO 使用 `--emergencydecel.warning-threshold inf` 抑制紧急制动类日志，并关闭每步进度打印，制动逻辑及其他警告保持原样。旧值 `1.1` 只是阈值，severity 更大时仍会打印。

`run.policy_timing=True` 在南湖配置中默认启用。右侧显示每次策略推理的 ms、输入帧、阶段和批次大小，以及最近 30 秒曲线。计时覆盖完整且已同步完成的策略调用，不包含训练更新、物理步、规控和显示传输；第一次调用可能包含编译初始化。两环境合批显示整批延迟，评估显示批次 1；随机预填不冒充 RL 推理。测量只通过独立显示通道发送，不加入策略观测、动作或训练损失。可用 `--run.policy_timing False` 关闭计时及其显示传输。

CLI 默认在 `--output` 旁边单独保存该次 rollout 的 episode 日志，`--log-dir` 可指定位置。环境的 `episodes.jsonl` 保存每回合 reward/cost、场景、seed、reason 和配置；每回合保存全局路径，不将全部训练轨迹永久积累到内存。需要做离线数据集时可直接在你的采样 Driver 上挂载 transition 回调。

## 7. 传感器和故障语义

真实后端使用 CPU IMU 帧栅栏等待精确帧号、碰撞回调有界等待，并在候选终止奖励提交前额外等待和重查碰撞。默认 `sensor_timeout_s=.5`、`collision_grace_s=.01`、`terminal_grace_s=.1`，可按目标机负载调整。检查与完成帧标记在同一把锁内完成。

CARLA 不提供跨传感器的“本帧无碰撞”ACK；IMU ACK 也不是 collision 流已完成的证明。极迟回调仍可能在已返回转移后到达。此时环境在下一步执行控制前、下一次 reset 或 close 明确抛出同步错误，并记录 `invalid_episodes.jsonl`，不静默修改已返回的奖励。这样的 episode 数据应作废；如已进入在线 replay，需停止本次训练并排除相应数据。默认 `envs.restart=False`，不会自动吞掉错误继续收集。该设计是可配置的有界同步措施，不是绝对的事件缺失证明。

连接失败、出生失败、IMU 缺帧或镜像失败也抛异常，不把旧状态伪装成有效转移。异常和日志 I/O 失败均会释放传感器、SUMO、actor、世界设置和租约。close 可重复调用。

## 8. 已验证与待验证

- 核心 env、成本/奖励、终止/截断、动作范围、端口租约、日志故障和异步传感器测试。
- 真实 Embodied 的 Space、CheckSpaces、BatchEnv、Driver 和进程式环境测试，不依赖伪造 Embodied 类。
- 10 类路线的 RL 一步交互离线闭环均到达；随机动作 rollout 正确截断，网页实际读到 action/目标/reward/cost。

这些离线验证不会被标成 CARLA 实测。本机无 CARLA API，目标机需要先运行第 1 节真实交互，再启动 Dreamer 训练；本次没有执行模型训练。

原环境验证：10 路线结果见 `reports/rl_route_coverage/results.json`，随机策略样例见 `reports/rl_bicycle_random.json`，网页预览见 `reports/rl_dashboard_preview.png`。复用评估测试包括真实 Embodied 双进程自行车交互、回放隔离、worker 1 连续性、训练课程恢复及异常清理；均不代表已经完成目标机 CARLA 或神经网络训练验证。
