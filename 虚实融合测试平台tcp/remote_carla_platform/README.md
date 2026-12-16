# 南湖虚实融合测试平台

本机 SUMO 虚实融合测试入口见[南湖本机 SUMO 测试平台](docs/local-sumo.md)。

地图为 `test_6_15` 时，「测试任务 → 环岛评估场景」提供 `RB-01` 至 `RB-05`。选择预设会填入对应的 WGS84 起终点和 0 辆背景车，并在地图上预览两点。确认后按现有流程下发任务。两端路线和仿真评估命令见[右侧主环岛五场景对照评估](../../sumo_carla_cosim/RL_ENV.md#右侧主环岛五场景对照评估)。

## 在这台 Windows 电脑上运行

在本目录打开 PowerShell，然后运行：

```powershell
powershell -ExecutionPolicy Bypass -File .\Start-Demo.ps1
```

打开 [本机平台](http://127.0.0.1:8765)，选择背景车数量，点击 **创建并开始**。使用 `../test_tcp/test.csv` 回放历史实车轨迹，网页标记为「回放演示」。地图、任务、暂停、继续、停止和轨迹回看都可在这个模式操作。此模式的任务在进程退出后清空，背景车由演示场景生成。

在其他机器安装依赖后运行：

```powershell
python -m pip install -r requirements.txt
python run_platform.py demo
```

底图由南湖 OpenDRIVE 驾驶车道的路面几何生成。全局 3D 可按住 Shift 拖动来旋转和倾斜，全局俯视固定为北向上。主车跟拍从车尾后上方沿航向朝前看，主车鸟瞰从正上方跟随并保持车头朝上。两种主车视角会在收到定位后自动跟随。实时背景车轨迹默认隐藏，开启后显示最近 5 秒，载入历史轨迹后可查看记录中的轨迹分段。更换地图后，在当前工作区使用 `python build_map.py --config config.json` 重新导出底图。

## 使用 Redis 和 CARLA

两台 Ubuntu 分开运行时，见 [双机联调说明](docs/two-ubuntu.md)。

双机通讯通过后，在仿真服务器按 [2080 的 CARLA–SUMO 接入说明](docs/cosim-2080.md) 启动 `worker --scene cosim`。

固定远程部署时，使用 [2080 的单入口与分阶段任务说明](docs/staged-server-2080.md)。`python run_platform.py server` 同时启动 Web 和联仿 Worker。

1. 为每一台机器准备同一份配置。车辆、地图 ID、Redis 频道、Redis 键前缀需一致。数据文件和 XODR 路径按各机器的文件布局配置。仓库自带的相对路径以配置文件所在位置为基准。
2. 台架单机可以用 `docker compose up -d redis` 启用本机 Redis，或使用测试网络里的 Redis。Compose 绑定到回环地址并启用 AOF 持久化。跨机器部署在 VPN 或私有网络内配置 Redis ACL/TLS，连接串可由环境变量 `NANHU_REDIS_URL` 注入。Web 监听地址与端口可配置，跨网络访问通过实验室的认证网关。
3. 用 CARLA 0.9.15 启动仿真服务，使用随该版本分发、匹配当前 Python 解释器的 CARLA Python API。Worker 所在环境安装 `requirements-carla.txt`，Web 安装 `requirements.txt`，车端只需 `redis`，使用 ROS2 数据源时从已配置的 ROS2 环境启动。
4. 按下表启动服务后，在网页创建任务。先用 CSV 接通真实 CARLA，再切实车。一套配置对应一个活动任务、一个车端 Agent 和一个 CARLA Worker。

| 进程 | 命令 |
|---|---|
| Web | `python run_platform.py backend --config config.json` |
| CARLA Worker | `python run_platform.py worker --config config.json` |
| CSV 回放 Agent | `python run_platform.py agent --source csv --config config.json` |
| 实车 ROS2 Agent | `python run_platform.py agent --source ros2 --config config.json` |
| 实车文件源 Agent | `python run_platform.py agent --source live --config config.json` |

CARLA 机器暂时无法使用时，可以运行 `python run_platform.py worker --scene demo` 来单独验收 Redis 通信。各主机同步系统时间后再采集延迟数据。后台 API 交互文档随服务发布在 `/docs`。

### 地图与车端接口

正式配置通过 `test_6_15` 绑定 `../../nanhu_map/carla_huandao_map1.xodr`，使用该 XODR 的 `geoReference`。平面坐标按原型的投影、平移与 CARLA Y 轴反向约定转换。仓库外历史 TCP 配置配的是 `pcd_map.xodr`（内部名称 `all_map_1`），它的投影原点与任务书指定地图不同。到 CARLA 台架时用同一批已验证实车样本核对轨迹和航向后，确认 `offset_x`、`offset_y`、`heading_offset_deg`。如果实车验证用的是另一张地图，将实际资产与参数一起配置，并重新导出网页地图。

ROS2 源订阅现有 `/global_info`（`sensor_msgs/msg/Imu`）。字段按照现有车端 `DataTransfer_wl.cpp` 的赋值读取：

| 数据 | ROS2 字段 |
|---|---|
| 采集时间 | `header.stamp` |
| 纬度、经度、度制航向 | `orientation_covariance[0:3]` |
| 车速 | `orientation.w`，默认 m/s，通过 `ros_speed_scale` 配置 |
| 转向反馈 | `angular_velocity.x`，按现有车端信号定义读取 |

车辆原有 CAN、ROS2 发布和执行逻辑继续由原系统负责。平台输出完整背景车快照到 `agent.background_output`（默认 `run/background.json`），供后续验证模块读取。任务停下、数据过期或 Redis 掉线时快照清空。消费者要按任务 ID、序号和时间戳检测新鲜度。

文件源的 `run/ego.json` 由车上定位程序通过临时文件和原子替换更新，使用以下结构：

```json
{
  "timestamp": 1796700000125,
  "position": {"latitude": 30.51456575, "longitude": 114.331905},
  "motion": {"speed": 8.5, "heading": 90, "steering_angle": 5.2}
}
```

`timestamp` 使用实际采样的 Unix 毫秒。有效定位和最新采集时钟从车端源传递，平台丢弃陈旧、过快超前和乱序数据。实车任务由网页停止，CSV 回放在末尾自动标记完成。起终点用于任务配置和 CARLA 道路检查，是否按实际抵达终点自动结束可在实车验收时确定。

## 验收

迁移到另一台车端时，使用 `config.vehicle.json` 及[车端迁移说明](docs/vehicle-migration.md)。该配置集中管理 SSH、Web、定位、任务握手和背景车文件。

```powershell
python -m pip install -r requirements-test.txt
python -m unittest discover -s tests -v
```

用真实 Redis 做回归时设置 `NANHU_TEST_REDIS_URL`，测试将用独立键和频道前缀验证 Pub/Sub、任务持久化与重连。生产部署建议从任务书的固定频率开始：CARLA 20 Hz，双向车辆数据各 10 Hz，网页 10 Hz。

1. CSV + 真实 CARLA：用 0、1 和多辆背景车校验地图位置、航向、生成数量及 Actor 清理。
2. Redis 断线：运行中断开车端并发停止命令，重连后核对双方都确认停止、后台没有继续显示旧帧。
3. 封闭场地实车：先停车验证定位与收发，再低速验证场景。持续运行 30 分钟，按任务书记录掉线、有效频率、P50/P95 和同步偏差。

使用网页任务 ID 执行 `python measure.py <task_id> --output run/history.json`，可导出任务历史原始帧并生成应用层采样频率、P50、P95。实际延迟定义和时间同步条件见下方协议文档。

协议及时间戳详见 [Redis 通信协议](protocol/redis_channels.md)。
