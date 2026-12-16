# 全 Python 规控与联仿

入口：`run_python_onsite.py`。Python 中直接完成：XODR 全局规划 → 每回合加载新参考线 → 自车/障碍物读取 → Frenet 轨迹决策 → 横纵向控制 → CARLA VehicleControl。无需启动 ROS2、C++ AutoDrive 或 TCP/UDP 桥。

初始化接触与驾驶碰撞分开记录，启动时先落地稳定再开始决策；相机在生成主车后立即跟随。新诊断及补丁说明见 [初始化碰撞修复](SPAWN_COLLISION_FIX.md)。

## 运行

实时路径与转角面板使用 `--draw-path --dashboard`，无需额外 Python 包；全局线、选中局部轨迹和转角含义见 [实时显示说明](LIVE_DISPLAY.md)。

500 个课程场景可通过 `--curriculum scenarios/nanhu_curriculum/manifest.json` 加载；各回合同时切换主车路线、背景交通配置与种子，详见 [课程场景说明](CURRICULUM.md)。主车使用红色，背景车使用绿色。

默认使用 `examples/nanhu_route_carla.json`：出生点、途径点、终点全部填写 CARLA 原始 `x,y`。出生点保留填写位置，途径点和终点匹配 XODR 中心线；详见 [XY 输入说明](XY_INPUT.md)。

将完整包解压到工作目录，保持 `sumo_carla_cosim` 与 `nanhu_map` 相邻。进入 **新解压目录** 后：

```bash
cd ~/zw/text_map/sumo_carla_cosim

# 先做离线运动学回放，不需要 CARLA、SUMO、ROS 或 numpy
python run_python_onsite.py --offline --episodes 2

# 启动 CARLA 后，在 carla_0915 环境运行实际联仿
python run_python_onsite.py --gui --follow --realtime --draw-path --episodes 2
```

实际联仿要求 CARLA Python API 与服务器版本一致，且 `SUMO_HOME` 指向 SUMO 安装目录。使用默认的 `vehicle.lincoln.mkz_2017` 物理主车，可通过 `--ego-blueprint` 指定目标电脑中存在的车型。默认连接 `127.0.0.1:2000`。

两个回合使用不同全局规划请求：

```bash
python run_python_onsite.py --gui --follow --realtime --episodes 2 --request examples/nanhu_route.json examples/nanhu_route_outer.json --output reports/python_onsite.json
```

每回合重新读取请求并生成全局路径，重新建立 CARLA 世界和 SUMO 仿真，生成物理主车并清空控制器状态。原交通文件中的 SUMO `Auto` 自动发车仅从临时副本移除；原地图和交通文件不变。背景车仍由 SUMO 控制，物理主车在 SUMO 中的镜像由 CARLA 位姿和速度驱动。

`--desired-speed 4` 设置期望速度（m/s），默认 4。`--config examples/python_onsite_config.json` 可配置算法参数；`--dt` 为仿真时间步，默认 0.1 秒，最大 0.1 秒；`--steps` 为单回合步数上限，默认 1800。不同时运行旧 `run_nanhu_cosim.py` 或其他负责 tick 的客户端。

## 迁移了哪些原代码

| 原 C++ 逻辑 | Python 实现 |
| --- | --- |
| 自车/障碍物转换、每回合参考线加载 | `models.py`、`carla_scene.py`、`reference.py`、`OnsiteController.reset()` |
| `solve_quartic_lon`、`solve_quintic_lat`、`discretize` | `trajectory.py` |
| 5 秒轨迹、0.1 秒采样、0.2 m/s 终端速度撒点 | `PlannerConfig` 与 `planner.py` |
| 加速度、jerk、终端速度约束 | `_candidates()` |
| `CTRA_ob`、OBB 分离轴碰撞、六点距离 | `geometry.py`、`_predict()`、`_collision_and_cost()` |
| 中心/障碍物/一致性/效率代价 | `_candidates()`，默认权重 20、100、0.1、200000 |
| 曲率限速、前车跟随、终点停车 | `_speed_limit()` 与 `step()` |
| `control_path` 空间五次曲线、51 点、五点加权预瞄 | `_tracking()` |
| 林肯参数的前馈与固定 LQR 增益 | `control.py` 的 `feedforward()` 和 `lqr_feedback()` |
| `PID_position`、制动查表、转角滤波 | `LongitudinalControl`、`BrakeLUT`、`SteeringFilter` |

原制动表已复制到 `python_onsite/assets/brake_lut_speed_pressure.csv`，运行时不依赖 ROS 工程目录。前馈车辆参数和固定 LQR 系数来自原实现；实际 CARLA 车辆的最大前轮转角用于归一化转向命令。车身尺寸从物理车辆读取。

这是面向当前**车辆交通、前进行驶**的规控主链路迁移，不是整个 ROS 工程的逐行翻译。原泊车 Hybrid A*、行人激进预测、特殊车辆类型的完整分支及旧地图硬编码交通灯/路口站点区间未接入本版本。未做 C++ 与 Python 全流程逐帧数值等价声明；多项式边界条件和前馈/LQR 系数有独立测试。

## 明确的修正与适配

- 自车、障碍物、全局路径统一为右手 map 系，位置米、航向弧度、速度 m/s。不会把 m/s 再除以 3.6。
- 保留真实车身宽度，不沿用旧代码为了筛选而缩窄障碍物的逻辑；采样检查当前可用车道边界。
- 先按实测笛卡尔位姿检查当前 OBB 重叠，候选轨迹的初始横向速度来自实测运动状态；预测覆盖 t=0，避免原预测从 0.1 秒起、碰撞从 1 秒后起的时间错位。
- 无安全轨迹、已重叠或参考线状态无效时直接输出制动，不访问空轨迹。
- 默认终点容差为 1 米，不沿用旧代码在距终点 12–15 米时固定停住的地图相关行为。
- 原 100 Hz 下 30 点转角滤波改为按 0.3 秒窗口换算，避免在 10 Hz 仿真中造成 3 秒滤波窗口。
- 对 SUMO 驱动的 CARLA 镜像车，从 TraCI 读取速度。镜像车 `get_velocity()` 常为零，不能把它们都当成静止车。
- SUMO 中物理主车的影子到达临时路线末端时会重新创建，物理 CARLA 主车保持不变；影子速度由物理主车更新。

## Python 数据接口

```python
from python_onsite import OnsiteController, EgoState, Obstacle

controller = OnsiteController()
controller.reset(global_route, episode_id=1)  # global_route 是全局规划返回的字典

ego = EgoState(x=10.0, y=20.0, yaw=0.1, vx=3.0)
obstacles = [Obstacle(id=9, x=25.0, y=20.0, yaw=0.1,
                      speed=1.0, length=4.5, width=1.8)]
result = controller.step(ego, obstacles, dt=0.1)

# 直接施加到 CARLA
# vehicle.apply_control(carla.VehicleControl(
#     throttle=result.throttle, brake=result.brake, steer=result.steer))

# 新回合，允许起终点和途径点完全不同
controller.reset(next_global_route, episode_id=2)
```

`EgoState.vx,vy` 是车身坐标系纵向/横向速度，`yaw_rate` 单位 rad/s，`ax,ay` 单位 m/s²；`Obstacle.speed` 是非负速率，`yaw` 是 map 系航向，尺寸为完整长宽。控制器的 `Decision.steer_deg` 是左正前轮角度，`target_speed` 是期望 m/s，`brake_bar` 是原查表压力。最终 `throttle,brake` 在 0–1，CARLA `steer` 在 −1–1（右正）；任意非零制动会覆盖油门。

可选上游决策输入：

```python
result = controller.step(ego, obstacles, dt=0.1, decision={
    "episode_id": 2,
    "step_id": 0,
    "target_speed": 3.0,
    "target_lateral": 0.0
})
```

`target_lateral` 为相对全局参考线左正的米制偏移，周围 ±1 米生成候选，并检查车道边界。回合 ID 和步号可省略；提供时必须匹配当前回合及调用步号，否则拒绝旧决策。上游期望速度受当前曲率、前车和终点限速约束。此接口已就绪，尚未导入 Dreamer 模型。

## 结果和验证边界

默认结果写到 `reports/python_onsite.json`，包含每回合状态及逐帧位置、速度、横向误差、控制量、候选数量和计算耗时。各回合的全局规划文件写入相邻 `episode_001/` 等目录。`passed` 要求到达终点并降速到 0.2 m/s 以下；碰撞或步数耗尽分别标记 collision/timeout，不冒充成功。

`--offline` 使用简化自行车运动学模型，验证算法和数据闭环，不代表 CARLA 轮胎动力学结果。目标机仍需验证转向标定、制动压力映射、物理路面和实际交通交互。本机无 CARLA API，因此没有把真实 CARLA 规控闭环标为已跑通。

完整测试：`python -m unittest discover -s test -v`。包中保留真实南湖 XODR 的两条不同路线离线结果及 `reports/python_onsite_preview.png`。

本机验证：全部 42 项测试通过。两条不同南湖路线的离线回合均到达并停车，分别运行 814/856 步，最大绝对横向误差为 0.233/0.194 米；本机平均规划耗时约 19 毫秒/步（无交通的离线回放，不代表目标电脑性能）。另实跑仅背景车的 SUMO 10000 步：19 辆车全部到达，0 碰撞，确认临时副本没有 SUMO 自动主车。结果见 `reports/python_onsite_two_episodes.json` 与 `reports/onsite_background_sumo.json`。
