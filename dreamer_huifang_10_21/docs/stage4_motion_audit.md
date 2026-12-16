# 阶段四：1024步后运动与覆盖诊断

用户服务器报告：同一128/32前缀窗口、v预测，32步meanADE18.252m/FDE19.335m，1024步meanADE6.209m/FDE9.350m。恒速基线ADE1.776m/FDE4.227m；1024步motion_valid_rate0、road_valid_rate0.078125。增加更新确实有效，但无法仅据此将剩余问题归因为训练步数。

本次只新增只读诊断脚本 `embodied/envs/audit_trajectory_motion.py`。它不修改模型、损失、阈值、数据或归一化器，不执行训练，也不会注入 SUMO。

诊断同时比较四种来源：模型的全部K候选、重采样后的录制八维状态、按模型同样方法从真实位置重建的状态、恒速基线。输出每个运动阈值的违反数量、峰值的95分位数、初始速度衔接误差、排除最初3个间隔后的内部jerk，以及有地图时的道路检查比例。单条轨迹可能同时违反多个阈值，违反数量不能相加当作总失败数。

还会统计选中窗口实际覆盖的episode和父场景数量。128个相邻窗口可能只覆盖很少父场景；这个数量必须从当前索引读取，不能用窗口数代替。train诊断固定在epoch0的目标选择；训练过程中目标选择每epoch变化。val使用anchor最近完整目标。train/val差异可提供线索，不能单独证明过拟合或泛化。

本地校验（单个上传的episode，非用户服务器val）：128窗中原始/重建真实轨迹均121条通过暂定运动检查（94.53%），恒速128条全部通过。另用已有32步本地v模型审计8窗，生成的32条候选全失败，主要涉及jerk、速度、加速度和偏航；审计ADE/FDE等与原采样评估逐项完全一致。已验证已知匀速案例和front_bumper_center道路转换，源数据哈希保持不变。没有据此认定服务器1024步模型的具体失败原因。

## 服务器运行

将 `stage4_motion_audit.zip` 放在项目根目录后解压；包内只有新增脚本和本说明，不覆盖原训练模块：

```bash
cd /home/ubuntu/zw/dreamer_huifang_10_29
unzip -o stage4_motion_audit.zip

RUN="$PWD/sumo_fpi_log/20261021-105954_osrp_sumo_lag_vector_danger_sumo_None_0"
LONG="$RUN/stage4_real_v_1024_20261029_213332"
MANIFEST="$RUN/stage4_windows_20261029_172323/window_dataset_manifest.json"
SPLIT="$RUN/stage4_dataset_20261026_151923/split_manifest.json"
POOL="$RUN/posttrain_episode_pool"
AUDIT="$LONG/motion_audit_$(date +%Y%m%d_%H%M%S).json"

env -u LD_LIBRARY_PATH -u LD_PRELOAD \
  python -u embodied/envs/audit_trajectory_motion.py \
  --checkpoint "$LONG/latest.pt" \
  --dataset-manifest "$MANIFEST" --split-manifest "$SPLIT" --input-root "$POOL" \
  --output "$AUDIT" --train-limit 128 --val-limit 32 \
  --batch-size 8 --samples 4 --sampling-steps 20 --device cuda:0 --seed 0
```

使用latest.pt以对应刚报告的第1024次更新，batch/K/采样步数与原报告相同。先校验清单和checkpoint指纹，再运行两个split。`--train-limit 0` 或 `--val-limit 0` 表示跳过对应审计，不表示全量。当前服务器应保持两者为128/32。

保存的JSON包含最坏jerk案例，终端摘要省略这些案例，便于贴回结果。重点字段：`splits.*.coverage`、`sources.*.motion_valid_rate`、`violation_counts`、`peak_p95`、`road_valid_rate`。若只有生成轨迹明显失败，优先研究其衔接和抖动；若真实轨迹也大量失败，先检查轨迹重建、暂定阈值和地图绑定；若train明显好于val且覆盖极少父场景，再考虑扩大独立场景覆盖。道路检查始终是当前绑定地图上的离散检查，非仿真验证。
