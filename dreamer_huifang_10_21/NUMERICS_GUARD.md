# FP32/FP16 数值保护与 NaN 定位

这份补丁用于 Dreamer 训练端。它修复 FP32 未检查非有限梯度就更新参数的保护缺口，并在策略动作进入环境前报告数值异常。它不保证已定位或消除了这次目标 GPU 上最先产生 NaN 的算子；下一次报错会提供更早、更具体的定位信息。

## 更新行为

- 对世界模型、actor、dual actor 和使用公共 `jaxutils.Optimizer` 的各 Q 网络，检查原始 loss、梯度、梯度范数、旧参数/Adam状态，以及候选更新、参数、Adam状态。
- 仅当全部通过检查，才同时提交参数和优化器状态。拒绝的步骤不推进该优化器的有效更新计数。良好步骤保持原有 Optax 数值更新与状态结构，不增加 checkpoint 状态字段。
- FP32 检测到坏步骤时，在该次训练调用结束后立即抛出 `FloatingPointError`，不等 `metrics_every` 日志间隔。同一步多个优化器失败会全部列出，不将字典排序误认为实际执行先后。
- FP16 在 scale 高于原有下界时，元素级梯度溢出仍可按已有机制降低 scale、跳过该步；到 scale 下界仍失败，或出现有限梯度的范数溢出、坏 loss/参数/状态/候选更新，立即报告。有限梯度的真实范数溢出不能靠降低 loss scale 修复，不会无限重试。
- 即使保留的旧 FP16 `apply_if_finite` 包装器超过1000次容忍，外层检查也不允许坏梯度写入参数。

主/对偶约束乘子的手工更新不经公共 Optimizer；如果它们使后续 loss 非有限，loss 检查会拦截对应网络更新。本补丁没有重新设计这些乘子的学习规则，也不会自动清理已经损坏的 checkpoint。

## 推理定位

推理前检查输入观测和传入 carry；推理后检查编码器输出、RSSM latent 标志、动作及其他输出、传出 carry。报错给出阶段、字段路径、shape、dtype 和首个非有限位置。优化器报错给出模块路径、失败项及可用的首个坏参数/梯度叶子名称。

编译函数的 `_numerics` 阶段标志在 JAXAgent 内移除，不进入 Driver、环境、replay 或模型观测。不会用0、旧动作或其他有效值替代 NaN，也不关闭现有 `CheckSpaces`。

`cost_pos_acc`、`cont_neg_acc` 等无对应样本时的统计 NaN 不作为训练失败依据。全局 `jax.debug_nans=True` 可能先停在这类原有统计上，本补丁无需开启它。

## 新日志

保留原 `*_loss` 的含义和键，额外提供：

- `*_loss_unscaled`：原始标量 loss。
- `*_loss_scaled`、`*_loss_scale_used`：本次求导使用的 scaled loss 和 scale。FP32 scale为1。
- `*_update_applied`、`*_update_rejected`、`*_update_norm`：是否提交更新以及实际更新范数。
- `*_grad_zero_fraction`、`*_grads_finite`、`*_grad_norm_finite`、`*_loss_finite` 等健康指标。
- `*_numerics_error`、`*_bad_grad_index`、`*_bad_param_index`：失败标志及定位索引。

Q loss 汇总现按确切的优化器 loss 键取值，避免把新增的 `loss_finite=1` 误记为 critic loss。逐次健康检查会增加一次小型标志同步及设备端归约，训练吞吐可能下降；不逐步把全量模型参数传回 CPU。

## 部署

### 主策略反传故障现场与重放

后续版本会在致命训练异常时保存**出错前**的完整变量树（含参数、Adam和其他训练状态）、实际输入batch、传入carry、这一次真实PRNG输入和当前指标，同时保存完整解析后的配置、观测/动作空间、库版本、源码指纹及设备环境白名单。发生致命异常时整个主机训练变量树回滚到这一步之前，异常信息仍会保留原始优化器/梯度位置。

默认保存到配置 `logdir` 下的 `numerical_failures/update_.../`，以报错中打印的 `Saved failure inputs:` 路径为准。可用环境变量 `DREAMER_NUMERICS_DIR` 指定保存目录。正常更新不进行额外文件I/O；保存失败会明确说明磁盘/权限错误，不掩盖原始数值异常。现场包含 `metadata.json` 和 `inputs.pkl`，不作为恢复训练的checkpoint使用。

出现下一次异常后，在同一训练环境、同一GPU上执行打印的命令，例如：

```bash
python replay_numerics_failure.py "/实际保存路径/update_00005918_..." 2>&1 | tee numerical_replay.log
```

它只重放保存的那一次模型更新，不启动CARLA、不重新采样batch或PRNG，也不写回原checkpoint。默认开启JAX NaN/Inf算子调试；仅在重放进程中用安全分母处理空类别统计，避免原有统计的正常0/0先触发调试。正常训练中的统计与所有loss公式保持原样。默认恢复捕获的CUDA可见设备/编译环境并保留设备索引，同时释放初始化模型再放入现场参数，避免多保留一套GPU参数和Adam树。

回放脚本在初始化临时模型时关闭 JAX 的 NaN 和 Inf 调试，直到打印 `Running captured update:` 才运行现场更新。之前保存的现场可直接使用更新后的 `replay_numerics_failure.py` 重放。

`--no-debug-nans` 可只复现保护层的异常报告；`--platform cpu` 可做CPU对照，但不保证重现GPU的数值行为。源码和库版本默认必须匹配；`--allow-source-change`、`--allow-version-mismatch` 仅用于有意做差异对照。只加载本程序在本地生成的可信现场包，目前只支持单训练设备的重放。

用户报告的5918次更新已经确定为主actor反向梯度异常；`actor/dist_out/out/bias` 是首先报告的坏梯度叶子，不能直接认作NaN产生的原始算子。独立分布扫描未复现该故障，故本版未凭猜测替换策略分布或loss目标。要继续修正实际根因，需要下一次保存的现场和重放得到的算子栈。

先停止训练，将累计补丁 `dreamer_actor_failure_replay_fix.zip` 放在 `~/ZW/dreamer_carla_sumo/`，然后执行：

```bash
cd ~/ZW/dreamer_carla_sumo/dreamer_huifang_10_21
unzip -o ../dreamer_actor_failure_replay_fix.zip
python -m unittest discover -s tests -p 'test_numerics*.py' -v
```

测试输出应显示实际运行的测试，不应全部跳过；需要你现有训练环境中的 JAX、Optax、TFP、NumPy。还可运行合成数据 CPU 冒烟测试：

```bash
python tests/smoke_numerics_agent.py
# 包括真实小模型的现场保存/独立重放检查：
python tests/smoke_numerics_agent.py --capture-and-replay
```

随后使用原训练命令，保留已确认的 `--jax.precision float32`。本补丁不包含 `configs.yaml`，不修改学习率、训练比例、奖励权重或 CARLA/SUMO 文件，也不包含本地下载的测试依赖。

再次出现数值问题时，保留第一段 `FloatingPointError` 的完整内容。FP32 的坏步骤会主动停止训练，这是保护和定位的预期行为；需要根据具体模块/层继续修正产生异常的计算。已经非有限的模型或 Adam 状态不会被修复，需使用有限的早期 checkpoint 或重新训练。

## 验证范围

本地27项数值/JIT/Ninjax/现场保存测试全部通过，无跳过；另通过8项环境适配测试。真实小型 Dreamer 完成3次训练更新、有限动作推理、现场保存和独立进程重放，并将注入编码器的 NaN 定位在策略端。独立审查发现的问题已修正并补充回归，无剩余重要问题。

数值测试使用单设备 CPU JAX0.4.35、Optax0.2.4、TFP0.25；生产代码已通过 Python3.8 编译。目标 GPU、目标机库版本、多设备 pmap 以及长程 CARLA 强化学习效果仍需实测。

额外独立分布扫描分别使用JAX0.4.35/TFP0.25和JAX0.4.18/TFP0.19，在所测38801个参数组合及采样种子中未出现非有限梯度。Windows没有用户JAX0.4.13对应的可用二进制，因此这不等于对目标机原始故障的精确复现，也不构成该分布在所有GPU场景下安全的证明。
