# 阶段四：从速度序列积分生成轨迹

日期：2026-10-30。本次保持数据集、归一化器、时序网络、v预测目标和30帧位置输出不变，新增可选 `--trajectory-space velocity`。被扩散的变量改为每个0.2秒间隔的速度，再从实测目标位置积分得到未来轨迹。它仍是直接轨迹生成，没有引入CVAE或预训练TrafficModel。

## 当前报告能确定的问题

用户1024步模型的诊断表明：

- train128只覆盖1个episode、1/108个父场景；val32只覆盖1个episode、1/14个父场景。当前结果不是779/98个episode的整体质量。
- train生成512条、val生成128条候选全部运动失败。train平均ADE5.85m，恒速1.31m；val平均ADE6.21m，恒速1.78m。训练样本自身也未拟合到足够质量。
- val真实录制状态、用真实位置重建的状态均100%通过运动和道路检查。不能用放宽阈值解释或掩盖生成失败。
- val生成轨迹的初始速度跳变95分位70.90m/s，内部jerk95分位6136.89m/s³，明显超过真实重建轨迹的0.202m/s和12.91m/s³。问题同时存在于起点和轨迹内部。

本地先试了两组位置空间导数Huber辅助损失；1024步后仍运动0，ADE反而变差。那些研究代码和权重没有加入正式训练。接着测试速度表示，使用相同固定8个真实train窗口、seed0、网络、优化器、T100、v预测。原位置表示1024步ADE3.768m、运动0；速度表示原型及正式实现的对照结果约ADE0.507m、运动37.5%。这是固定训练批次检查，既不是用户服务器val，也不是全池泛化或仿真验收。

这里的运动通过率沿用暂定阈值，尚未按车型标定；所有候选仍保留 `simulation_verified:false`。

## 数据和接口保持一致

数据加载器继续返回归一化的 `future_xy[B,30,2]`。速度编码只读取它作为训练标签，以及条件中的历史目标anchor：

```text
interval_v[t] = (normalized_xy[t] - normalized_xy[t-1]) * frozen_xy_std / dt
interval_v_normalized = (interval_v - frozen_velocity_mean) / frozen_velocity_std
```

其中第一个前置位置来自实测目标历史末帧。已有八维归一化器的vx/vy统计直接复用，不重新拟合。当前ego-centric坐标是围绕固定ego anchor的旋转/平移，速度只旋转、不减ego速度，因此位置差分与速度字段使用一致的坐标系。

采样后将区间速度反归一化，再积分：

```text
future_normalized_xy = normalized_recorded_anchor
                     + cumulative_sum(interval_v * dt / frozen_xy_std)
```

公开 `training_loss` 输入和 `sample` 输出仍是位置；输出保持 `[B,K,30,2]`，世界坐标还原、位置参考和候选导出契约不变。积分从已知位置起步，并不硬性保证速度、加速度、jerk或道路有效性；这些指标继续按原规则检查。没有裁剪、投影或后处理平滑。

`prediction_type=v_prediction` 表示扩散的预测目标，`trajectory_space=velocity` 表示被扩散的数据空间，两者是不同配置。新的`TrajectoryCodec`保存冻结的统计buffer。默认`trajectory_space=position`；旧epsilon/v checkpoint缺少此字段时保持原位置模式和原状态键。不能把旧位置权重在采样时临时解释成速度权重。

速度编码需要完整未来和有效实测anchor；现有窗口已保证完整目标轨迹。新模式遇到部分future mask会明确报错，不跨未知位置差分。原位置模式保留原有部分mask行为。条件分支仍只读取历史和静态条件，未来标签不进入条件编码器。

## 服务器受控对照

同步本次代码，或将 `stage4_velocity_space_update.zip` 放进项目根目录后应用。已完整同步新代码时跳过补丁应用。

```bash
cd /home/ubuntu/zw/dreamer_huifang_10_29
unzip -o stage4_velocity_space_update.zip
patch --dry-run --batch --forward -p1 < stage4_velocity_space_update.patch &&
patch --batch --forward -p1 < stage4_velocity_space_update.patch
python embodied/envs/train_trajectory_diffusion.py --help
```

帮助中应出现 `--trajectory-space {position,velocity}`。继续使用同一128/32窗口和1024步，仅更换表示：

```bash
RUN="$PWD/sumo_fpi_log/20261021-105954_osrp_sumo_lag_vector_danger_sumo_None_0"
MANIFEST="$RUN/stage4_windows_20261029_172323/window_dataset_manifest.json"
SPLIT="$RUN/stage4_dataset_20261026_151923/split_manifest.json"
POOL="$RUN/posttrain_episode_pool"
DATA=(--dataset-manifest "$MANIFEST" --split-manifest "$SPLIT" --input-root "$POOL")
VELRUN="$RUN/stage4_velocity_1024_$(date +%Y%m%d_%H%M%S)"

env -u LD_LIBRARY_PATH -u LD_PRELOAD \
  python -u embodied/envs/train_trajectory_diffusion.py "${DATA[@]}" \
  --output "$VELRUN" --train-limit 128 --val-limit 32 \
  --epochs 64 --max-steps 1024 --batch-size 8 \
  --base-dim 16 --dim-mults 1 2 --condition-dim 32 \
  --diffusion-steps 100 --prediction-type v_prediction --trajectory-space velocity \
  --sampling-steps 20 --samples 4 --device cuda:0 --seed 0 --log-every 64
```

成功报告应包含两项配置、`exit_code:0`和checkpoint往返检查通过。不要直接比较不同表示的扩散损失绝对值；比较同一val窗口上的米制ADE/FDE与运动/道路有效率。

如需诊断同一1024步模型，用latest.pt保持比较一致：

```bash
env -u LD_LIBRARY_PATH -u LD_PRELOAD \
  python -u embodied/envs/audit_trajectory_motion.py "${DATA[@]}" \
  --checkpoint "$VELRUN/latest.pt" --output "$VELRUN/motion_audit.json" \
  --train-limit 128 --val-limit 32 --batch-size 8 --samples 4 \
  --sampling-steps 20 --device cuda:0 --seed 0
```

这轮仍然是单父场景前缀上的表示对照。确认连续性和质量改善后，正式训练/评估需要覆盖108个train父场景、14个val父场景；现有`--train-limit 0`/`--val-limit 0`可使用全split，但本次没有在本地运行完整池。冻结划分与normalizer保持不变。

## 本地验证范围

已新增已知速度/任意anchor/不同xy与速度尺度的编码逆变换、batch/K轴与梯度、无效anchor与mask、解析DDPM/DDIM积分输出、真实格式CLI/checkpoint/采样等回归。完整测试194项通过（48.985秒）。GPU新模式、完整951池、服务器held-out质量和SUMO执行仍待外部验证。实际原型和生产对照证据位于`docs/stage4_diffusion_diagnosis/velocity_space_1024/report.json`及`docs/stage4_velocity_update/controlled_production_1024/report.json`。
