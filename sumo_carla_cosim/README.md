# 独立 SUMO–CARLA 联合仿真模块

新增 Dreamer 交互环境：一维期望车速动作、真实联仿 reset/step、31 维交通＋32 维路线观测、reward/cost 与终止/截断；默认仅网页监控，见 [强化学习环境说明](RL_ENV.md)。先检查：`python run_rl_env.py --episodes 1 --dashboard`。

实时显示路径与转角：添加 `--draw-path --dashboard`，同时在 CARLA 和本机浏览器观察全局参考线、局部规划轨迹、前轮角与速度曲线，见 [实时显示说明](LIVE_DISPLAY.md)。

环岛内提速：可加载 `--config examples/python_onsite_speed_up.json`，同时提高期望速度与弯道速度参数，见 [速度调参说明](SPEED_TUNING.md)。

已生成右侧主环岛 500 个课程场景，5 个阶段、10 类入口出口路线；主车红色、背景车绿色，支持按编号和路线类别运行，见 [课程场景说明](CURRICULUM.md)。

出生点、途径点和终点现在可统一填写 CARLA 的原始 `x,y`，默认请求为 `examples/nanhu_route_carla.json`；填写方法和补丁运行命令见 [XY 输入说明](XY_INPUT.md)。

新增全 Python 规控：[运行与迁移说明](PYTHON_ONSITE.md)。`python run_python_onsite.py --gui --follow --realtime --episodes 2` 可接管物理主车，运行时无需 ROS2 或 C++ 规控；`--offline` 可先验证运动学闭环。

新增：以新地图 **XODR** 为唯一拓扑来源的 Python 全局规划，支持起终点、途径点、A*、车道中心线和去抖平滑，见 [全局规划说明](GLOBAL_PLANNER.md)。运行：`python plan_global_route.py --request examples/nanhu_route_carla.json --output-dir routes/nanhu`。

从 `OpenCDA_5_14` 提取，运行时无需 OpenCDA、Dreamer、ROS、TensorFlow、PyTorch、OmegaConf 或感知/规划组件。原项目源码未修改。保留来源文件的版权与许可证说明。

## 文件与职责

| 文件 | 职责 |
| --- | --- |
| `cosim/sumo_simulation.py` | 启动/连接 SUMO，TraCI 步进，车辆生命周期与交通灯接口 |
| `cosim/carla_simulation.py` | CARLA 客户端、生成/销毁车辆、更新车辆位姿 |
| `cosim/bridge_helper.py` | 双向坐标、车头/车中心、车型、灯光转换 |
| `cosim/map_loader.py` | 使用 XODR 生成 CARLA 世界 |
| `cosim/synchronization.py` | SUMO ↔ CARLA 车辆映射、同步步进和交通灯同步 |
| `cosim/vtypes.json` | 从原工程保留的 CARLA 车型映射表 |
| `run_nanhu_cosim.py` | 南湖地图最小验证入口与 JSON 结果输出 |

提取时去掉了 `CoScenarioManager` 对 `ScenarioManager`、`CavWorld`、车辆管理器和算法碰撞预测的依赖。地图参数沿用原来的 XODR 加载配置。独立版本使用路网实际 `netOffset`，去掉原转换函数将偏移强制覆盖为零的逻辑；南湖地图偏移为零。CARLA 镜像车辆的 SUMO 占位路线选择普通道路，避免选择内部连接道路。GUI 开关由命令行决定。南湖交通流中的 `npc_van` 使用 `delivery` 类别，原车型表中没有对应项；独立版本为该类别增加可用厢式车蓝图候选，避免漏车。XML 解析改用 Python 标准库。

## 搬到另一台电脑

复制当前整个目录和工作区里的 `nanhu_map`，保持下面结构即可，不需要复制整个 OpenCDA：

```text
工作目录/
  nanhu_map/
    carla_huandao_map1.xodr
    nanhu.net.xml
    nanhu.rou.xml
    nanhu.sumocfg
  sumo_carla_cosim/
    cosim/
    run_nanhu_cosim.py
    requirements.txt
    ...
```

也可以通过 `--map-dir /path/to/nanhu_map` 指定地图目录。默认路径相对于脚本定位，与终端当前目录无关。

## 环境

1. 安装 SUMO，并设置 `SUMO_HOME` 为 SUMO 安装目录，其中应包含 `bin` 和 `tools`。
2. 使用目标 CARLA 服务器发行包对应的 Python 环境和 CARLA Python API。原 OpenCDA 环境配置为 Python 3.8，默认 CARLA 版本为 0.9.12；以目标电脑实际安装为准。不要直接使用本机默认的 Python 3.14 进行旧版 CARLA 联仿。
3. `traci`、`sumolib` 从 `SUMO_HOME/tools` 加载，除此之外无需安装训练依赖或其他 pip 包；`requirements.txt` 中仅记录环境依赖说明。
4. 先启动 CARLA 服务器，再执行下面的联仿命令。客户端和服务器版本必须一致。默认连接 `127.0.0.1:2000`，可通过 `--host`、`--port` 修改。

Windows PowerShell 的 SUMO 环境变量示例（路径按实际安装修改）：

```powershell
$env:SUMO_HOME = 'C:\Program Files (x86)\Eclipse\Sumo'
```

Linux 示例：

```bash
export SUMO_HOME=/usr/share/sumo
```

## 验证顺序

进入 `sumo_carla_cosim` 后执行：

```bash
# 只检查 XML、地图输入和路线连接；不需要 CARLA 或 SUMO Python 模块
python run_nanhu_cosim.py --check-only

# 单独验证 SUMO，10000 步 × 0.1 秒
python run_nanhu_cosim.py --sumo-only --steps 10000 --output reports/sumo.json

# 启动 CARLA 服务器后，运行 1800 步（180 秒）双向联仿
python run_nanhu_cosim.py --gui --follow --realtime --output reports/cosim.json
```

联仿入口会通过 XODR **重新生成 CARLA 世界**。只运行一个负责 tick 的同步客户端；不要同时启动旧的 `safe_main`、其他联仿脚本或 ROS tick 驱动。`--realtime` 按墙钟放慢播放，去掉可尽快完成测试。主车 `Auto` 和背景车在本阶段均由 SUMO 驱动，在 CARLA 中创建无物理模拟的镜像；尚未接入算法或规控。

默认不接管交通灯（`--tls-manager none`）。具备对应 OpenDRIVE 信号 ID 的地图可选 `sumo` 或 `carla` 指定信号源。信号 ID 不对应的交通灯不会自动匹配。

`egoType`、`npc_sedan`、`npc_suv` 等是 SUMO 自定义车型名称，与 CARLA 蓝图名称不同属于正常情况。原程序对此输出 WARNING，独立版本现改为 INFO，默认不再刷屏；找不到任何可用车型时仍输出 ERROR。当前 `passenger` 类别按类别随机选车，因此名称为 `npc_suv` 的车也可能显示为轿车或厢式车，尚未逐个按车身尺寸或外观匹配。

结果包括主车位移、发车/到达、碰撞、瞬移，以及联仿模式下的镜像生成失败数、水平位姿误差、CARLA 车道覆盖采样。任一步异常返回非零退出码并写入 `status: failed`。主车需移动至少 1 米，联仿需成功镜像主车、无生成失败，水平同步误差不超过 0.25 米，车道采样全部落在驾驶车道，才判通过。车道覆盖失败需检查新地图几何，不能仅凭两侧车辆位姿一致判断地图已经对齐。

## 后续接入接口

```python
from cosim.sumo_simulation import SumoSimulation
from cosim.carla_simulation import CarlaSimulation
from cosim.synchronization import SimulationSynchronization

sumo = SumoSimulation(cfg_file, step_length=0.1, sumo_gui=False)
carla = CarlaSimulation('127.0.0.1', 2000, 0.1, xodr_path)
sync = SimulationSynchronization(sumo, carla)
try:
    for _ in range(1800):
        # 后续在这里提交 CARLA 主车控制，然后由此处统一推进时钟。
        sync.tick()
        # sync.sumo2carla_ids: SUMO ID -> CARLA ID
        # sync.carla2sumo_ids: CARLA ID -> SUMO ID
finally:
    try:
        sync.close()  # 销毁镜像，恢复 CARLA 时钟设置
    finally:
        sumo.close()
```

外部创建的 CARLA 车辆会被同步到 SUMO；其控制和销毁由外部调用方负责。以后如果将主车改由 CARLA/ROS 控制，需要先从 SUMO 交通文件中移除 `Auto` 的自动发车，避免生成两辆主车。不要直接给当前由 SUMO 驱动的镜像车辆施加 CARLA 控制。

## 当前验证记录

本机已使用 SUMO 1.24.0 实跑 10000 步，仿真时间 1000 秒：20 辆车出发并全部到达，主车轨迹累计约 294.05 米，碰撞和瞬移均为 0，结果见 `reports/nanhu_sumo.json`。这只证明 SUMO 侧与路线通过。

本机无 CARLA Python API、未启动 CARLA 服务，因此 CARLA 地图生成、渲染、双向同步与车道对齐尚未实测。命令行回归测试：`python -m unittest discover -s test -v`。独立模块编译检查已通过。原 OpenCDA 测试套件在本机默认 Python 中有 7 个模块因缺少 `numpy` / `cv2` 无法导入（`test_drive_profile_plotting`、`test_ekf`、`test_kf`、`test_localization_debug_helper`、`test_ml_manager`、`test_planer_debug_helper`、`test_sensor_transformation`）。
