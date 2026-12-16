# 南湖本机 SUMO 测试平台

此入口使用本机 Web、SUMO 和内存任务存储。主车由实车定位驱动，SUMO 按定位、航向和速度同步主车镜像，让它参与背景交通交互。背景车由 SUMO 生成和推进。网页下发的起终点通过任务文件交给车端规控。

## 启动

需要已安装 SUMO。将 SUMO 的 `bin` 放入 `PATH`，或者将 `SUMO_HOME` 设为 SUMO 安装目录。Python 需要能导入 `traci`、`sumolib`，可使用 SUMO 的 `tools` 目录或与已安装 SUMO 版本匹配的 Python 包。

```bash
python -m pip install -r requirements-sumo.txt
python local_sumo.py
```

在 Nuvo 的 Ubuntu 20.04 上，可用系统 Python 3.8 创建 SUMO 平台专用环境，避免和 `safedreamer` 共用依赖。系统需要已安装 `python3-venv`。`requirements-sumo.txt` 会按 Python 版本选择 Uvicorn。平台依赖中没有 `phonopy`。

```bash
/usr/bin/python3 -m venv run/sumo-venv
run/sumo-venv/bin/python -m pip install --only-binary=:all: -r requirements-sumo.txt
run/sumo-venv/bin/python -m pip check
run/sumo-venv/bin/python local_sumo.py --source csv
```

当前 Windows 工作区也可运行 `./Start-LocalSumo.ps1`。指定解释器用 `-Python`，同时查看 SUMO GUI 可用 `-Gui`。Unix 平台可用 `python local_sumo.py --gui`。

打开 [本机 SUMO 网页](http://127.0.0.1:8770/)。选取起终点和背景车数量，点击「下发融合测试任务」。服务收到定位后显示主车。规控就绪文件到达后开始仿真，也可以在台架上点击「规控已就绪，开始测试」。定位超时会暂停 SUMO 推进，恢复定位后继续。运行中可暂停、继续或结束。

本机网页通过 HTTP 实时流接收快照。SUMO 默认以 20 Hz 推进和发布背景帧，定位读取上限为 20 Hz，网页快照频率为 30 Hz。自车实际新帧率受定位源的上报频率限制。

## 主车接入

- `live` 为默认模式。定位模块持续原子写入 `run/local-sumo/ego.json`，格式为 `{"timestamp":实际Unix毫秒,"position":{"latitude":纬度,"longitude":经度},"motion":{"speed":米每秒,"heading":正北顺时针度}}`。
- `ros2` 模式用 `python local_sumo.py --source ros2` 或 `./Start-LocalSumo.ps1 -Source ros2`，在能收到车端 `/global_info` 的 ROS2 Python 环境启动。
- `csv` 模式用 `python local_sumo.py --source csv` 或 `./Start-LocalSumo.ps1 -Source csv`，回放历史实车轨迹并模拟规控就绪。回放完成后自动结束。

`config.sumo.json` 中的 `agent.task_state`、`agent.control_ready_file` 和 `agent.background_output` 分别是任务起终点文件、规控就绪文件和背景车输出文件。格式沿用[车端迁移说明](vehicle-migration.md)。本机平台的输出目录默认是 `run/local-sumo`。

使用现有 Onsite 规控时，在 ROS2 环境启动平台和规控桥接。默认的本机配置已对齐车辆 ID、地图 ID 和任务文件路径。改动平台端口时，同步修改 `config.onsite.local-sumo.json` 的 `agent.web_url`。

```bash
python3 local_sumo.py --source ros2
```

在另一终端执行。

```bash
python3 onsite_bridge.py --config config.onsite.local-sumo.json
```

网页下发起终点后，Onsite 发布 ROS2 `/global_plan`，并把同一条路径转换为 WGS84 坐标上传。实时地图用紫线绘制全局路径，并在图例显示规划距离。路径可以在收到自车定位前显示。收到有效定位后，Onsite 按位置和航向匹配全局路径，允许主车从匹配到的路段进入局部规划。匹配位置需在控制器跟踪范围内，且主车航向与路径方向相差不超过 90°。联调中，Onsite 将本机 SUMO 背景帧桥接到 `/obs_info`。

Onsite 同时将局部规划轨迹和本周期输出的目标速度、前轮转角同步到网页。局部轨迹用绿线显示，地图下方绘制最近 30 秒的目标速度、定位源上报的实测车速和前轮转角指令。

底图使用对应南湖 OpenDRIVE，实际背景交通使用 `nanhu.net.xml`。历史任务保存在本次 Web 进程内，退出后会清空。
