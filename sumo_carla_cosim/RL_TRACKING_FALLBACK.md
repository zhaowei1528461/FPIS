# RL 横向跟踪回退和转角变化率

此修改用于 `NanhuCosimEnv` 的 RL 终端速度控制模式，保持当前 RL 纵向请求、加减速度和 jerk 轨迹约束。没有增加 AEB 或轨迹碰撞检测，也没有修改奖励权重。

## 转角变化率随实际车速变化

原有 0.3 秒加权平均滤波后，再限制相邻控制指令的差值：`abs(delta[k]-delta[k-1]) <= rate(abs(vx)) * dt`。这里是地图坐标系的等效前轮角，单位为度；CARLA steer 的正负转换保持原样。第一帧从 0° 开始限制，换回合清空滤波状态。

| 实际车速 | 变化率上限 | dt=0.1 秒的单帧最大变化 |
| --- | --- | --- |
| ≤2 m/s | 60°/秒 | 6° |
| 4 m/s | 40°/秒 | 4° |
| ≥6 m/s | 20°/秒 | 2° |

2–6 m/s 间线性插值。参数是待实车仿真标定的控制初值，并不是经过车辆动力学验证的极限。低速急弯仍可累积到所需大转角，只限制单步变化，不按绝对转角 25°直接剔除。

参数默认值在 `python_onsite/models.py` 的 `PlannerConfig` 中。也可在 RL 配置 `planner_config` 所指向的 JSON 中增加这些键（保留文件已有参数）：

```json
{
  "steer_rate_low_speed_mps": 2.0,
  "steer_rate_high_speed_mps": 6.0,
  "steer_rate_low_speed_deg_s": 60.0,
  "steer_rate_high_speed_deg_s": 20.0,
  "tracking_fallback_seconds": 0.3,
  "tracking_fallback_max_error_m": 0.5
}
```

## 新横向轨迹不可行时

1. 新路径完整通过走廊和 Frenet 几何检查后才更新缓存，同时保存多项式的实际有效长度。
2. 新路径越界时，从当前 station 开始重用旧路径剩余部分，按当前车辆状态重新计算反馈转角。只复用横向路径，纵向仍执行本次 RL 请求。
3. 连续回退最长 0.3 秒，每帧重新校验：剩余路径至少 `max(1m, abs(vx)*dt)`、当前横向距离旧路径不超过 0.5m、航向差不超过 45°、旧路径仍在当前可用走廊内且没有奇异点。不向旧多项式有效区间外外推；新轨迹恢复正常后清零回退计时。设 `tracking_fallback_seconds=0` 可关闭回退。
4. 回退不可用或超时，则最后一个正常物理 tick 保持上一次有限幅转角，继续使用当前 RL 纵向请求，返回真实动作后的观测，然后结束回合。不插入额外 tick、替代全制动或重复旧观测。

`tracking_failure` 使用 `truncated=True, terminated=False`，Dreamer 收到 `is_last=True, is_terminal=False`，下一步自动 reset。实际碰撞、出路、越过终点或到达终点优先采用对应真实结果。几何失败沿用已有 `reward.timeout` 惩罚；不会单独增加碰撞 cost。非预期代码异常、CARLA/SUMO 通信和同步故障仍报错，避免错误数据进入训练。

## 诊断

环境 info/回合结束日志增加 `tracking_fallback`、`tracking_failed`、`tracking_fallback_elapsed_s`、`tracking_diagnostics`（新路径/回退失败原因及越界位置）、`steer_raw_deg`、`steer_smoothed_deg`、`steer_command_deg`、`steer_rate_limit_deg_s`、`steer_rate_limited`。网页的大转角读数和原有曲线使用最终受限指令；API 的 `steering` 增加滤波前、平均后、变化率和限幅状态。回退时显示实际复用的横向路径。

## 部署

训练停止后，将 `onsite_tracking_fallback_fix.zip` 放到 `~/ZW/dreamer_carla_sumo/`：

```bash
cd ~/ZW/dreamer_carla_sumo/sumo_carla_cosim
unzip -o ../onsite_tracking_fallback_fix.zip
python -m unittest discover -s test -q
```

补丁基于已安装此前奖励修改的当前训练环境，携带此前终端速度、曲率/停车奖励逻辑和 NPC 镜像修复。特意不包含 `python_onsite/rl_config.py`、示例 JSON 和场景文件，保留你已调好的奖励权重和场景起点。未重新引入已撤回的自车出生修改。生产修改只在联仿包内，无需替换 Dreamer 适配器。

本地验证使用离线车辆和模拟 session，另有真实 Embodied process worker 的截断/自动 reset 测试；这些不代表已在目标 CARLA 服务器完成验证。
