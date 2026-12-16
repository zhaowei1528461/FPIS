# 南湖主车 PPO-Lag 和 DSAC-T-Lag 对比

两种算法走同一个 CARLA/SUMO 南湖环境。输入是 `state(31)` 与 `route(32)` 拼接后的 63 维 `float32`，输出是一维连续动作 `[-1,1]`，沿用已有目标车速映射、底层控制、环境 reward、cost 和回合终止规则。

PPO-Lag 使用独立的代价状态值网络 `V_C` 和代价 GAE，策略更新使用 `(A_R - λ A_C) / (1 + λ)`。日志中的 `qc_target_mean` 是代价 GAE 对动作代价回报的估计。DSAC-T-Lag 保留上游分布式奖励 critic，单独拟合动作代价 critic `Q_C`，在原有 Actor loss 上加 `λ Q_C(s,a)`。两种方法均按完整回合的未折扣 cost 更新 `λ`，默认每回合约束 `0.5`、初始 `λ=0`、投影梯度步长 `0.01`、代价 critic 折扣 `0.99`。SafeDreamer 原有 PID 按其训练配置运行。 [OmniSafe PPO-Lag](https://github.com/PKU-Alignment/omnisafe/blob/main/omnisafe/algorithms/on_policy/naive_lagrange/ppo_lag.py) · [OmniSafe SAC-Lag](https://github.com/PKU-Alignment/omnisafe/blob/main/omnisafe/algorithms/off_policy/sac_lag.py)

`--algo ppo` 与 `--algo dsact` 仍可运行纯奖励对照组。

## 目标机准备

在 `~/ZW/dreamer_sumo_ppo` 解压更新包。下面的独立 Conda 环境复用 `zwenv` 里的 CARLA Python API 与仿真依赖。训练入口通过 `--upstream` 从两个独立的 checkout 加载算法。

```bash
cd ~/ZW/dreamer_sumo_ppo
conda create -n nanhu_baselines --clone zwenv
conda activate nanhu_baselines

mkdir -p rl_upstream
git clone --branch v2.7.0 --depth 1 https://github.com/DLR-RM/stable-baselines3.git rl_upstream/stable-baselines3
git clone --depth 1 https://github.com/Jingliang-Duan/DSAC-v2-StableBaselines3.git rl_upstream/DSAC-v2-StableBaselines3

python -m pip install --index-url https://download.pytorch.org/whl/cpu 'torch>=2.3,<3'
python -m pip install 'gymnasium==1.1.1' 'numpy==1.26.4' cloudpickle pandas matplotlib tensorboard
```

每次训练直接从指定 checkout 加载原算法，日志记录对应提交、库版本、环境参数和训练种子。复现实验时，可按 `run_config.json` 的 `upstream_commit` 切回同一提交。

## 短程检查

一个 CARLA 实例使用环境 JSON 里配置的端口，默认 `2000`。

```bash
python -u dreamer_huifang_10_21/train_nanhu_sb3.py \
  --algo ppo-lag --upstream rl_upstream/stable-baselines3 --seed 0 \
  --workers 1 --steps 64 --ppo-rollout-steps 32 --ppo-batch-size 16 \
  --logdir ./nanhu_sb3_smoke

python -u dreamer_huifang_10_21/train_nanhu_sb3.py \
  --algo dsact-lag --upstream rl_upstream/DSAC-v2-StableBaselines3 --seed 0 \
  --workers 1 --steps 64 --dsact-learning-starts 32 \
  --logdir ./nanhu_sb3_smoke
```

分别确认两个新目录都有 `model_final.zip` 和 `metrics.jsonl`，并在后者看到 `train/cost_critic_loss`。DSAC-T-Lag 还会记录 `train/qc_policy_mean`。若短程检查期间已有完整回合，可同时检查 `scores.jsonl` 和 `lag/multiplier`。

## 三种种子的正式训练

示例预算为每个模型 500,000 个环境动作步。使用两个 CARLA 实例时默认端口为 `2000` 和 `2010`。与其他对比组使用同一个环境 JSON、场景顺序及步数预算。`--seed` 指定训练种子，每个场景的交通种子仍由已有场景清单控制。

```bash
set -e
STEPS=3000000
EVAL_CASES="$PWD/runs/20261207-182650_nanhu_structured_large_cosim_nanhu_0_ep2000/baseline/holdout_cases.jsonl"
for SEED in 0 100 200; do
  python -u dreamer_huifang_10_21/train_nanhu_sb3.py \
    --algo ppo-lag --upstream rl_upstream/stable-baselines3 --seed "$SEED" \
    --workers 2 --steps "$STEPS" --cost-limit 1.2 --eval-cases "$EVAL_CASES"
  python -u dreamer_huifang_10_21/train_nanhu_sb3.py \
    --algo dsact-lag --upstream rl_upstream/DSAC-v2-StableBaselines3 --seed "$SEED" \
    --workers 2 --steps "$STEPS" --cost-limit 1.2 --eval-cases "$EVAL_CASES"
done
```

可以用 `--env-config` 传入正式实验使用的南湖 JSON。默认两个算法都用两层、每层 128 单元的 MLP，学习率 `3e-4`、折扣 `0.99`，各自使用原版算法的策略和价值更新。PPO 每个 worker 采集 1000 步再更新，批量为 100。两个 worker 时，步数预算取 2000 的整数倍，以完整 PPO rollout 对齐 DSAC-T 的样本数。

每个运行目录包含参数与版本、TensorBoard、`progress.csv`、仿真回合日志及最终模型。提供 `--eval-cases` 后，训练结束释放训练连接，再使用确定性动作逐条评估，生成 `eval_scenes.jsonl` 与 `eval_summary.json`。这份 `holdout_cases.jsonl` 是固定评估清单。若训练 JSON 包含这些场景，结果应报告为固定场景评估。

画训练曲线时直接读取 `scores.jsonl` 的 `step`、`episode/score` 和 `episode/cost`。后两列是每个已结束回合的原始累计 reward 和 cost。`metrics.jsonl` 另含 `episode/length`、`episode/cost_ema`、`lag/multiplier`、`lag/cost_limit` 与 critic 指标。横轴 `step` 是两个 worker 累计执行的动作步数。同一个 `step` 上可能有两个 worker 各自结束一回合。
