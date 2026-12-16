# 在 2080 接入 CARLA–SUMO

车端 `aaa-MS-7D48` 的 SSH 隧道和 CSV Agent 沿用已通过的启动方式。下面的更新和验收在服务端 `2080` 执行。

## 更新并启动

1. 把完整包 `nanhu-cosim-ubuntu-full.zip` 复制到 `2080` 的家目录。停止旧后台和 `worker --scene demo`，然后把完整包解压到新的部署目录。完整包含 Web、Agent、Worker、联仿桥接代码及南湖地图。若之前调整过 Redis、CARLA 或地图参数，启动前把这些设置同步到新目录的 `config.json`。

```bash
python -m zipfile -e ~/nanhu-cosim-ubuntu-full.zip ~/ZW/nanhu-cosim-full
cd ~/ZW/nanhu-cosim-full/'虚实融合测试平台tcp/remote_carla_platform'
python run_platform.py --help
```

2. 先启动 CARLA 0.9.15 服务，默认由 Worker 连接 `127.0.0.1:2000`。确认没有其他进程在推进这个 CARLA 实例。如果原来的联仿程序占用该实例，结束原进程再运行新的 Worker。新的 Worker 复用同一套联仿循环来推进 CARLA 和 SUMO。CARLA 的同步模式要求只有一个客户端推进 Tick。[CARLA 同步模式文档](https://carla.readthedocs.io/en/0.9.15/adv_synchrony_timestep/#client-server-synchrony)

3. 后台和 Worker 分别在两个终端启动。先在 Worker 的 Python 环境检查 CARLA、Redis、坐标转换和 SUMO 命令。若系统同时安装了多个 SUMO，请把 `SUMO_HOME` 指向所选安装目录，以便复用对应的 TraCI 工具。

```bash
# 终端一
python run_platform.py backend
```

```bash
# 终端二
command -v sumo
python -c 'import carla, pyproj, redis; print(carla.__file__)'
python run_platform.py worker --scene cosim
```

加上 `--sumo-gui` 可在有桌面环境的仿真服务器上查看 SUMO。默认配置从部署根目录加载 `nanhu_map/nanhu.sumocfg` 及同目录 XODR。其他配置可通过 `config.json` 的 `sumo.cfg`、`sumo.bridge`、`sumo.routes`、`sumo.vehicle_type` 或 `sumo.tls_manager` 指定，路径以配置文件所在目录为基准。

任务复用路线文件中的路线和车型。Worker 从 `sumo.routes` 的候选路线中选择符合起点距离约束的路线，通过 TraCI 插入车辆以维持任务指定的数量。原路线文件的发车时间表不会在任务模式自动加载。车到达终点后可补入新车辆，其 SUMO ID 会变化。网页的「当前 SUMO 路线」和点选车辆时的详情可用于核对路线。

## 双机验收

确保车端 Agent 在线，然后在 `2080` 的第三个终端依次执行：

```bash
python check_multihost.py smoke --scene cosim --count 0 --timeout 45
python check_multihost.py smoke --scene cosim --count 1 --timeout 45
```

第一条验证 GPS 自车可以推进联合仿真，且任务没有产生背景车。第二条还要求背景车同时具有 CARLA Actor ID 和 SUMO 车辆 ID。通过时检查 `worker_scene: cosim`、`background_count`、自车和背景车序号，以及 `stop: confirmed`。背景车速度读取真实 SUMO 状态，位姿从 CARLA 镜像读取，再沿用已验证的坐标转换返回经纬度和航向。

每个任务从南湖路网与路线定义创建自己的 SUMO 场景。车型和路线复用已有配置，背景车数量由网页或验收命令决定。出发位置按自车距离优先选择附近路线入口，实际发车受 SUMO 的车道和安全间距约束。任务暂停时暂停两侧推进，任务停止时清理自车和镜像车辆并退出该任务的 SUMO 进程。
