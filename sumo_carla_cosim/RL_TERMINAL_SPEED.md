# RL 终端速度控制

NanhuCosimEnv 现在自动启用 `OnsiteController(..., terminal_speed_control=True)`。动作映射仍是 [-1,1] 对应 [0,6] m/s，观测维度、场景选择及模型结构保持原样。独立 `run_python_onsite.py` 等非 RL 入口保持原规控模式。终端速度控制修改当时未改变奖励；后续经用户确认增加的奖励与实际越界结果见 `RL_REWARD_SHAPING.md`。

## 执行含义

RL 请求为纵向四次多项式的终端速度 `v(T)`，默认 T=5 秒，初始速度来自当前状态。保留既有多项式的首尾加速度为零的约定。可达时直接使用该速度，不再采样其他终端速度，也不按效率代价替换请求。

首尾加速度为零时，速度变化量 dv 的连续峰值加速度为 `1.5*abs(dv)/T`，峰值 jerk 为 `6*abs(dv)/T²`。因此按配置的最大加速度、最大减速度和最大 jerk 求最近可达终端速度。默认分别为 3 m/s²、3 m/s²、1000 m/s³；请求不可达时只做这项物理投影，不触发无解全制动。这些边界约束计划轨迹，不保证 CARLA 实测加速度或连续重规划之间的 jerk 满足相同界限。

RL 规划不调用曲率限速、前车跟驰限速、道路速度限速、终点停车包络、障碍物预测、轨迹碰撞剔除或障碍物距离评分。不再因抵达终点位置、当前车辆重叠或无安全轨迹发出 AEB。横向几何不可行时，先在有效域内短时重用上一条有效横向路径；回退不可用或超时后，以实际动作后的状态正常截断回合，原因为 `tracking_failure`。转角增加随车速变化的变化率限制，具体参数和结束语义见 `RL_TRACKING_FALLBACK.md`。回合退出后的资源清理仍会停车和销毁自车。

纵向计划可以越过参考路线末端，不会因越界剔除导致自动停车。横向跟踪仍沿既定参考路线，路线结束后不虚构新的转弯路径。环境按实际碰撞、出界、到达终点、超时等结果计算 reward/cost 和终止状态；实际越过终点容差范围后判为失败。到达终点的位置条件满足后即结束回合，高速到达不自动制动，但获得按 `goal / max(1, abs(实际车速m/s))` 缩小的到达奖励，详见 `RL_REWARD_SHAPING.md`。

控制器保留原有轨迹约第 4 秒处速度作为纵向控制目标的做法，T<4 秒时使用末端。油门 PI、制动查表和执行器饱和保留。RL 请求终端速度、计划终端速度、跟踪目标、实际车速是不同的量。

## 日志

- `requested_terminal_speed_mps`：RL 请求的终端速度。
- `planned_terminal_speed_mps`：物理约束处理后的终端速度。
- `physical_limited`：物理约束是否改变终端速度；`planner_limited` 保持兼容并使用同一含义。
- `controller_target_speed_mps`：轨迹第 4 秒（或末端）的控制目标。
- `safety_override`：正常 RL 模式不产生 AEB。

前三项也会出现在网页快照和逐帧 telemetry 中，不增加神经网络输入维度。

## 部署

停止训练，将 `onsite_rl_terminal_speed_fix.zip` 放入 `~/ZW/dreamer_carla_sumo/`，执行：

```bash
cd ~/ZW/dreamer_carla_sumo/sumo_carla_cosim
unzip -o ../onsite_rl_terminal_speed_fix.zip
```

随后使用原 Dreamer 启动命令。此次修改在独立联仿包内，不需要重新安装 Dreamer 适配器。补丁不包含 `examples/nanhu_rl_env.json`，不会覆盖已修改的 `start_scene`。补丁同时携带已有的镜像首 tick 修正。

验证结果：142 项联仿测试、7 项实际 Dreamer 适配器测试通过；包含双进程采样与评估复用。新增终端速度测试也在 Python 3.8 下通过。奖励函数和奖励配置文件的修改前后哈希一致。验证命令：`python -m unittest discover -s test -v`。真实 CARLA 服务器与神经网络训练需要在目标机验证。
