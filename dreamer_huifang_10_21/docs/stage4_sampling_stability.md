# 阶段四：采样稳定性诊断与 v 预测更新

日期：2026-10-29。服务器真实数据 32 次更新已经完成 GPU 训练、val 评估和 checkpoint 一致性检查，但报告 meanADE=27674.91m、恒速 ADE=1.7763m、运动/道路有效率=0。软件链路通过，生成质量未通过。本次新增一个显式的训练选项来缓解采样中的数值放大；不修改原始数据、划分、归一化器或 Dreamer。

## 诊断证据

在现有代码中，epsilon 预测按下式恢复干净轨迹：

```text
x0 = (xt - sqrt(1-alpha_bar) * epsilon_prediction) / sqrt(alpha_bar)
```

100 步 cosine 日程末端的 alpha_bar 为 2.428572e-7，epsilon 输出误差被放大约 2029.2 倍。它是当前公里级发散的重要来源；不能仅凭平均噪声损失下降判定生成质量。

检查使用上传的真实单 episode、固定 8 个 train 窗口、相同模型/seed/优化器，不使用独立 val。因此它们是机制诊断，不是泛化结果。

- 解析去噪器仅在代数检查中知道正确标签，DDIM20、DDIM100、DDPM100 均恢复正确轨迹；epsilon 最大归一化误差低于 1e-8，v 预测低于 2e-7。该解析标签不会进入学习模型的条件。
- epsilon 模型在固定批次训练1024次后，DDIM20平均ADE仍为8484.46m；DDIM100为7749.84m，DDPM100为7067.99m。单纯增加采样步数未解决这个问题。
- 已检查数据加载和坐标往返，误差约1e-6m。正常的坐标反归一化不会把已正确恢复的标签变成公里级轨迹。

| 固定批次更新次数 | epsilon DDIM20 平均ADE | v 预测 DDIM20 平均ADE |
| --- | ---: | ---: |
| 0 | 45970.25m | 25.87m |
| 32 | 28907.37m | 16.04m |
| 128 | 15578.86m | 9.52m |
| 256 | 12130.84m | 6.67m |
| 512 | 10165.98m | 4.65m |
| 1024 | 8484.46m | 3.77m |

这两组实验的采样运动有效率都为0。v 预测的1024步 minADE=1.79m，是依靠正确未来挑选 K=4 中最优候选的 oracle 指标，不能作为实际可用单轨迹误差。所有结果均未使用裁剪、地图投影或未来标签引导生成。

本地实验环境为 Python3.8.20、PyTorch2.3.0、NumPy1.24.3、CPU。服务器951个episode的v训练/val及GPU数值尚未验证。完整项目测试使用补充现有 base site-packages 的同一 Python/Torch 环境。

新回归测试先失败再通过；完整测试187项通过（41.227秒）。另外真实加载了更新前生成、没有prediction_type字段的epsilon checkpoint：标量误差指标及导出的target_states/target_history均与旧证据逐元素完全相同。真实H11/F30的v训练32步、保存加载一致性和独立采样导出也已在本地完成，明确标记为单episode的train-only检查。

原始证据保留于：

- `docs/stage4_diffusion_diagnosis/real_fixed_batch_1024/diagnosis.json`
- `docs/stage4_diffusion_diagnosis/real_fixed_batch_v_1024/diagnosis.json`
- `docs/stage4_diffusion_diagnosis/diagnose_sampling.py`

## 实现和兼容性

训练选项为 `--prediction-type v_prediction`，目标与采样转换一起切换：

```text
v_target = sqrt(alpha_bar) * noise - sqrt(1-alpha_bar) * x0
x0_prediction = sqrt(alpha_bar) * xt - sqrt(1-alpha_bar) * v_prediction
epsilon_prediction = sqrt(1-alpha_bar) * xt + sqrt(alpha_bar) * v_prediction
```

恢复 x0 不再除以末端微小信号。网络结构、输入/输出维度、日程、历史条件、mask 和归一化器不变；DDPM 和 DDIM 都使用匹配的转换。这是学习目标和参数化的调整，不是对输出轨迹做截断。

原接口默认仍为 `epsilon`，缺少 `prediction_type` 字段的旧 checkpoint 继续按 epsilon 加载。新训练把类型保存进 `model_config`；独立采样自动读取，不能把旧 epsilon 权重在采样时临时当成 v 权重。现有32步模型可保留作对照，新实验从头训练。

报告新增 `prediction_type` 和 `diffusion_prediction_loss`。历史 `noise_prediction_loss` 在 epsilon 模式中仍表示噪声MSE，在 v 模式中为 `null`，避免将 v 损失误报为噪声损失。ADE/FDE、恒速基线、运动检查和采样计时的定义保持不变。

公式参考：[DDIM 原论文公式12](https://arxiv.org/html/2010.02502v4)、[Diffusers DDIM 参数说明](https://huggingface.co/docs/diffusers/v0.26.0/en/api/schedulers/ddim)。实现不依赖 Diffusers 包。

## 服务器下一步

先同步更新后的三个模块：`trajectory_diffusion.py`、`trajectory_training.py`、`train_trajectory_diffusion.py`（均位于 `embodied/envs/`），或应用更新补丁包：

```bash
cd /home/ubuntu/zw/dreamer_huifang_10_29
unzip -o stage4_v_prediction_update.zip
patch --dry-run --batch --forward -p1 < stage4_v_prediction_update.patch &&
patch --batch --forward -p1 < stage4_v_prediction_update.patch

python embodied/envs/train_trajectory_diffusion.py --help
```

帮助中应出现 `--prediction-type {epsilon,v_prediction}`。已有完整新代码同步时，跳过补丁应用。

先重复与之前相同的128/32窗口、32次更新，只有预测类型改为v，以便进行受控比较：

```bash
RUN="$PWD/sumo_fpi_log/20261021-105954_osrp_sumo_lag_vector_danger_sumo_None_0"
MANIFEST="$RUN/stage4_windows_20261029_172323/window_dataset_manifest.json"
SPLIT="$RUN/stage4_dataset_20261026_151923/split_manifest.json"
POOL="$RUN/posttrain_episode_pool"
DATA=(--dataset-manifest "$MANIFEST" --split-manifest "$SPLIT" --input-root "$POOL")
VPROBE="$RUN/stage4_real_v_probe_$(date +%Y%m%d_%H%M%S)"

env -u LD_LIBRARY_PATH -u LD_PRELOAD \
  python -u embodied/envs/train_trajectory_diffusion.py "${DATA[@]}" \
  --output "$VPROBE" --train-limit 128 --val-limit 32 \
  --epochs 2 --max-steps 32 --batch-size 8 \
  --base-dim 16 --dim-mults 1 2 --condition-dim 32 \
  --diffusion-steps 100 --prediction-type v_prediction \
  --sampling-steps 20 --samples 4 \
  --device cuda:0 --seed 0 --log-every 8
```

训练成功后生成离线图和候选，便于检查数值范围、连续性和物理指标：

```bash
env -u LD_LIBRARY_PATH -u LD_PRELOAD \
  python -u embodied/envs/sample_trajectories.py "${DATA[@]}" \
  --checkpoint "$VPROBE/best.pt" --output "$VPROBE/val_samples" \
  --split val --limit 32 --batch-size 8 --samples 4 \
  --sampling-steps 20 --export-limit 3 --device cuda:0 --seed 0
```

先比较真实验证报告和轨迹图，再决定是否延长小规模训练。32步、前缀子集、局部固定批次实验都不足以验收整体生成质量；运动检查仍使用暂定阈值，候选仍标记 `simulation_verified: false`。
