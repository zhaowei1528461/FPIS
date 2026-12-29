# 南湖第二轮对抗训练

默认背景策略为 GA2AD。需要用 Qwen 选择多辆车并由共享 PPO 按事件控制时，见[独立配置和 Stage 2 启动方式](../../sumo_carla_cosim/docs/qwen_residual.md#safedreamer-stage-2)。

第二轮在第一轮 SafeDreamer checkpoint 上开始。原始失败场景通过 `scene_id` 和 `seed` 重置，主车和交通由仿真重新推进。

## 更新顺序

每个训练周期先跑一组 PPO 回合，暂停 SafeDreamer 更新。再用相同场景和种子分别跑一次普通交通与一次 PPO 控制交通，两类数据进入新的 SafeDreamer 回放池。PPO 阶段只用当次仿真采到的时序样本更新，并保留执行掩码。两个 SafeDreamer 回合使用同一类主车策略；开启 SafeDreamer 对偶策略时，轮换收集主车主策略和对偶策略的数据。

PPO 读取各候选车辆的相对状态，从最近的 6 辆车中选 1 辆。在 GA2AD 激活层允许时向该车发送一个仿真步的纵向加速度指令，档位为 −1.5、−0.5、0.5、1.0 m/s²。SUMO 按原有交通约束执行。风险激活使用按车计算的近距离预测指标，完整轨迹 `cost` 仍由原南湖评估器计算。碰撞奖励只在下个仿真帧能把碰撞归到当步所选背景车时记入 PPO。PPO 和激活公式使用 GA2AD 原始实现，按南湖观测尺寸重新初始化权重。

## 目标机启动

在 `~/ZW/dreamer_carla_sumo` 解压 `nanhu_adversarial_stage2.zip`。补丁修改 Dreamer 和 CARLA/SUMO 联仿入口。包内 `ga2ad_stage2/` 保存原始的 `PPO.py` 和 `asm.py`，PyTorch 与第一轮的 JAX 环境需能在同一 Python 进程中导入。PPO 使用 CPU。

```bash
cd ~/ZW/dreamer_carla_sumo
patch --dry-run --batch -p1 < nanhu_adversarial_stage2.patch &&
patch           --batch -p1 < nanhu_adversarial_stage2.patch
```

准备第一轮本次运行的 `episodes.jsonl`，用绝对路径传入。多个文件可用逗号分隔。程序选择有背景车的碰撞回合，按 `scene_id + seed` 去重。若同一个日志包含多次运行，先提取第一轮对应的日志区间，再交给第二轮。`--env.cosim.config_file` 使用第一轮实际的南湖配置，含需要继承的 TTC 奖励等参数。

```bash
cd ~/ZW/dreamer_carla_sumo/dreamer_huifang_10_21
python -c 'import jax, torch; print(jax.__version__, torch.__version__)'
python -u train.py \
  --configs osrp_sumo_lag_vector nanhu_cosim nanhu_structured_medium nanhu_adversarial_stage2 \
  --env.cosim.config_file examples/nanhu_rl_env.json \
  --run.from_checkpoint nanhu_model_size_log/20261204-153044_nanhu_structured_medium_cosim_nanhu_0/checkpoint.ckpt \
  --nanhu_adversarial.failure_logs /absolute/path/to/stage1_episodes.jsonl \
  --run.steps 3000 \
  --logdir nanhu_stage2_log/
```

将示例 checkpoint 和配置路径换成第一轮的实际文件。先做 3000 步短跑，仿真会到当前回合结束再退出。续跑用 `python -u train.py --resume <第二轮实际目录> --run.steps 10000`。

标准输出应出现 `phase=ppo`、`phase=natural` 和 `phase=adversarial`。事件文件中的 `stage2/active_steps` 统计向背景车发送指令的次数，`ppo/optimizer_steps` 统计 PPO 实际执行的优化步数，`train/` 记录 SafeDreamer 更新。环境结束原因在新运行目录的 `episodes/train_worker_0/episodes.jsonl`。对比效果时可用同一份固定 checkpoint，在相同的测试场景和种子上分别评估普通交通和对抗交通。
