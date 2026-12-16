# 曲率与终点停车奖励

本次增加行为反馈，不修改 RL 请求的终端速度，也不恢复曲率/跟车限速、终点自动制动、AEB 或预测轨迹碰撞剔除。预测轨迹仍可越过终点。模型观测保持 state=31、route=32；新增指标仅进入 metrics/info 和日志。

## 奖励公式

使用每个实际物理步执行后的自车纵向速度 v、当前位置参考线曲率 k 和剩余路线距离 d，dt 为实际步长。

- 曲率项：`r_curve = -curve * max(0, v²*abs(k)/curve_comfort_accel - 1)² * dt`。只惩罚超过舒适阈值的部分，左右弯对称。这是参考线上的横向加速度估计，不是 CARLA 的横向加速度实测值。
- 终点门控：`g = (1 - clamp(d/stop_distance, 0, 1))²`。
- 终点速度项：`r_stop_speed = -stop_speed * g * (abs(v)/max_target_speed)² * dt`。
- 原正向速度奖励乘以 `1-g`，越接近终点越弱；前进、时间、横向误差、动作变化、碰撞、出界、超时以及 TTC cost 保持原逻辑。
- 到达终点项：`r_goal = goal / max(1, abs(v))`，仅在 `reason=goal` 时结算一次，v 为动作执行后的实际纵向车速，单位 m/s。v≤1 m/s 得到完整 goal；2 m/s 得到 goal/2；6 m/s 得到 goal/6。不会因速度高于原阈值直接取消到达奖励，也不将低于 1 m/s 的奖励放大。

没有按步支付停车正奖励，原地等候仍承受时间成本。到达终点区域即结束回合并支付一次按实际车速缩放的 goal 项，不再等待停稳。总 reward 仍为全部分项之和，可能还包含终点速度等惩罚。各分项出现在 `info.reward_components` 和网页/逐帧快照的 `reward_components` 中。action_repeat 下到达后立即停止，避免重复支付。

## 真实越过终点的结果

当当前位置投影已经到达路线末端时，才沿终点切线计算自车中心实际超越距离，避免环岛前段恰好位于同一终点平面另一侧时误判。该距离严格大于 `goal_overshoot_tolerance_m` 后，返回 `reason=goal_overshoot`、terminated=True、truncated=False，并给予一次 `-goal_overshoot` 奖励。它是任务失败，不自动增加碰撞 cost，不向车辆发出 AEB。

碰撞/出界结果优先；传感器在终止帧补报的碰撞也优先于到达或越界。到达条件为剩余路线距离≤`goal_distance`（默认1米）、距终点直线距离<3米；取消原来的实际速度绝对值<0.2 m/s 条件。实际越界超过配置容差仍优先判为失败；回合结束后禁止继续 step，必须 reset，不重复支付结果奖励。`arrive_dest` 现在表示到达终点区域，不能再当作停车成功率。

info 新增 `remaining_signed_m`（终点前正、沿末端切线越过后负）、`goal_overshoot_m`、`curvature_inv_m`、`lateral_accel_estimate_mps2`。原有 remaining 和 progress 的观测编码不变。

## 可调参数

默认值是初始实验配置，尚未经过真实 CARLA 训练标定；软惩罚不保证速度始终处于阈值以内，也不保证模型立即学会停车。可在你现有的 `examples/nanhu_rl_env.json` 合并以下字段，未填写的奖励权重继续使用默认值：

```json
{
  "goal_overshoot_tolerance_m": 3.0,
  "reward": {
    "curve": 1.0,
    "curve_comfort_accel": 1.2,
    "stop_speed": 2.0,
    "stop_distance": 15.0,
    "goal_overshoot": 100.0
  }
}
```

curve/stop_speed/goal_overshoot 是非负权重，设为 0 可关闭相应惩罚；curve_comfort_accel、stop_distance 和越界容差必须为正。stop_speed=0 不会关闭原速度奖励的终点渐弱，也不会关闭越界终止逻辑。

## 部署

停止训练，把 `onsite_goal_speed_reward_fix.zip` 放入 `~/ZW/dreamer_carla_sumo/`：

```bash
cd ~/ZW/dreamer_carla_sumo/sumo_carla_cosim
unzip -o ../onsite_goal_speed_reward_fix.zip
```

随后使用原训练命令。补丁保留前次终端速度控制、NPC 镜像修复和横向回退/随车速转角限幅，不包含你的 `python_onsite/rl_config.py`、examples JSON、场景或模型文件，不覆盖已调整的奖励权重或 start_scene。无需重新安装 Dreamer 适配器。保留原模型输入维度，但奖励和任务终止语义已改变，旧回放中的奖励不会自动重算。

验证：Python 3.8 下 193 项联仿测试、8 项实际 Dreamer 适配器测试通过，包含高速到达的一次性奖励、低速上限、action_repeat 结束和碰撞优先级。验证命令：`python -m unittest discover -s test -v`。真实 CARLA 和神经网络训练效果仍需在目标机验证。
