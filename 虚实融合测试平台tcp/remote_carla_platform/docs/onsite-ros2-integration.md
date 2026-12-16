# Onsite 规控接入南湖虚实融合平台

本接入使用工作区中的 Python Onsite 控制器和 XODR 全局规划器。ROS2 消息字段以三江工程的 `planning_wl/src/AutoDrive_onsite.cpp` 与 `DataTransfer_wl.cpp` 为参考。

## 1. 接口

| 接口 | 消息或文件 | 用途 |
| --- | --- | --- |
| `/global_info` | `sensor_msgs/msg/Imu` | 读取实车经纬度、航向和运动状态。Agent 也订阅此话题，负责向云端上报 |
| `run/task.json` | Agent 写入 | 取得地图、任务 ID、版本和网页下发的起终点 |
| `/global_plan` | `nav_msgs/msg/Path` | 发布 Onsite 采用的全局路径，位置为 XODR 的右手地图坐标 |
| `run/control_ready.json` | Onsite 写入 | 有有效定位且全局路径准备成功时回执，随后由 Agent 通知 Web |
| `run/background.json` → `/obs_info` | `visualization_msgs/msg/MarkerArray` | Agent 接收云端 SUMO 背景帧，Onsite 按三江协议发布并订阅障碍物 |
| `/onsite/ctrl_preview` | `sensor_msgs/msg/Imu` | 默认控制预览话题 |
| `/ctrl_info` | `sensor_msgs/msg/Imu` | 配置启用实车输出后使用的既有控制话题 |

`/global_info.orientation_covariance[0:3]` 是纬度、经度、正北顺时针航向。Onsite 从 `orientation.w` 读纵向速度，从 `linear_acceleration.y/z` 读横摆角速度和纵向加速度。由于实车上报的横向速度不稳定，Onsite 将车身坐标系下的 `vy` 固定为 `0 m/s`，并根据纵向速度和航向差计算相对路径的横向运动。Onsite 按 XODR 的地理参考统一投影自车、任务起终点及虚拟障碍物。服务器采用非零坐标或航向偏移量时，把相同设置填到 `config.onsite.json` 的 `onsite` 节。

`/obs_info` 按三江地理坐标障碍物格式编码。位置 `x/y/z` 分别存经度、纬度、km/h，`pose.orientation.x` 存正北顺时针航向度，`scale.x/y` 存车长和车宽厘米。进入 Python 规控时速度换回 m/s，尺寸换回米。背景包按当前任务和指令版本匹配，并检查有效期。有效的空帧表示场景当前没有背景车。

控制消息沿用 `orientation.x/y/z/w` 分别承载转向角度、目标速度 m/s、制动压力和模式。当前 Python 规控使用左正前轮角和 bar。原三江 `DataTransfer_wl` 负责下游映射及 CAN 发送。台架确认转角符号、压力单位、车型参数、订阅方超时处理和接管机制后，再配置实车输出。

## 2. 启动车端

迁移包保留 `虚实融合测试平台tcp`、`sumo_carla_cosim` 和 `nanhu_map` 的相对目录。解压后进入 `虚实融合测试平台tcp/remote_carla_platform`，两条命令使用同一个车端配置。远程地址、账号、Web 地址和 Redis 字段按当前服务端填写。已有 SSH 隧道时可设置 `"ssh": null`，并用现有两个本地转发端口。支持 ROS2 的 Python 需要能导入 `rclpy`、标准消息包、`redis` 和 `pyproj`。

### Foxy 与 Python 3.8

Ubuntu 20.04 上通过系统软件包安装的 ROS2 Foxy 使用系统 Python 3.8。先在平台目录用系统解释器创建一次虚拟环境。依赖文件固定使用支持 Python 3.8 的 Redis 客户端和坐标转换库。[ROS REP-2000](https://github.com/ros-infrastructure/rep/blob/master/rep-2000.rst#foxy-fitzroy-may-2020---may-2023)

```bash
source /opt/ros/foxy/setup.bash
/usr/bin/python3 -m venv --system-site-packages .venv-foxy
source .venv-foxy/bin/activate
python -m pip install -r requirements-foxy.txt
python -c 'import sys, rclpy, redis, pyproj; print(sys.version.split()[0], redis.__version__, pyproj.__version__)'
```

如果 ROS2 安装在自定义位置，加载该安装的 `setup.bash`。每个新终端先加载 Foxy 和车端原有 ROS2 工作区环境，再激活 `.venv-foxy`。两个进程都在这个环境里启动。

### 启动 Agent 和 Onsite

车端终端 A 启动 Agent。

```bash
python3 run_platform.py agent --config config.onsite.json
```

车端终端 B 启动 Onsite 规控。两个终端使用与车端定位节点一致的 ROS2 环境和 `ROS_DOMAIN_ID`。

```bash
python3 onsite_bridge.py --config config.onsite.json
```

先用预览话题验收。已有其他规控节点或障碍物桥接时，确认话题的发布者和坐标约定，避免把两套发布者接到同一个控制入口。

## 3. 验收顺序

1. 确认 `/global_info` 在更新，在网页上选择覆盖当前自车位置且行驶方向一致的路线，下发测试任务。起终点用于生成全局路径，局部规划从自车匹配到的路径位置开始。
2. 规控终端显示「全局路径已生成」。可用 `ros2 topic echo /global_plan --qos-durability transient_local` 核对路径。路线不可达时，终端会报告原因，任务继续等待就绪。
3. Agent 发送当前任务的规控就绪回执。网页进入测试运行中后，检查 `ros2 topic echo /obs_info` 中的虚拟背景车 ID 和位置。
4. 检查 `ros2 topic echo /onsite/ctrl_preview`。暂停、结束或输入失效时，规控退出行驶输出。已有控制输出的情况下会发布停止目标速度和配置的保持制动。
5. 预览和台架标定通过后，可将 `onsite.enable_vehicle_output` 改为 `true`，由 Onsite 向配置的车辆控制话题发布。检查 `ros2 topic info /ctrl_info --verbose`，确认参与实车控制的发布者符合当前车辆部署。
