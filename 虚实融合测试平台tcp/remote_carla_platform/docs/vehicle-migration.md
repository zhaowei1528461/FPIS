# 南湖虚实融合平台车端迁移说明

这份说明适用于把当前双机平台接到另一台车端，继续由服务端运行 Web、Redis 和 CARLA–SUMO。迁移包里的 `config.vehicle.json` 由车端 Agent 读取。首次接入时，把定位输出、规控就绪和障碍物输入接到下文的文件接口。同一套算法换到另一台车端时，通过配置修改地址、车辆标识和路径。

## 1. 填写车端配置

在车端解压迁移包，进入包含 `run_platform.py` 的目录。编辑同目录的 `config.vehicle.json`。文件中的相对路径以配置文件所在目录为基准。

| 配置项 | 当前示例 | 如何填写 |
| --- | --- | --- |
| `ssh.host`、`ssh.user`、`ssh.port` | `10.83.1.229`、`hmx`、`22` | 服务端机器的 SSH 地址、登录账号和端口 |
| `ssh.remote_web_port` | `8888` | 服务端 Web 实际监听端口 |
| `ssh.remote_redis_port` | `6379` | 服务端 Redis 实际监听端口 |
| `agent.web_url` | `http://127.0.0.1:18888` | 从车端打开网页和发送规控就绪信号所用的 URL。SSH 模式下填车端本地转发端口 |
| `redis.url` | `redis://127.0.0.1:16381/0` | 车端 Agent 所用的 Redis 连接串。SSH 模式下填车端本地转发端口和服务端实际 DB 编号 |
| `redis.key_prefix`、`redis.channel_prefix`、`redis.channels` | `nanhu:dev`、`nanhu.dev.` 和默认频道名 | 从服务端实际使用的 `config.json` 同步 |
| `vehicle_id`、`map_id` | `VEHICLE_001`、`test_6_15` | 与服务端配置一致。若在服务端为新车分配了新车辆 ID，车端也填同一个值 |
| `freshness_ms`、`history_limit` | `2000`、`18000` | 与服务端一致。车端会用相同的定位有效期和帧保留上限 |
| `frequencies.ego` | `10` | Agent 的目标定位上报频率，单位 Hz |
| `agent.source` | `live` | 实车 JSON 文件用 `live`，已有南湖 ROS2 消息用 `ros2`，CSV 联调用 `csv` |

示例里的 SSH 连接把车端的 `18888` 转发到服务端 Web 的 `8888`，把车端的 `16381` 转发到服务端 Redis 的 `6379`。这两个本地端口不同。如果改了端口，更新表里的对应配置即可。

如果车端已有 SSH 隧道，设置顶层 `"ssh": null`，两个 URL 仍填已有隧道的本地端口。若通过现有私有网络或网关直连，也设置 `"ssh": null`，两个 URL 分别填车端实际能够访问的 Redis 和 Web 地址。新车端配置直接使用 `redis.url`，旧启动命令使用的 `NANHU_REDIS_URL` 环境变量不会覆盖它。

## 2. 启动和验收

服务端沿用现有的 `python run_platform.py server`。同一套 Redis 命名空间切换车端时，先结束当前任务并停止原车端 Agent。

车端需要 Python 3.8 或更新版本和兼容的 Redis Python 客户端。使用自动 SSH 转发时还需要 OpenSSH 客户端。第一次接到新服务端时，用配置里的账号、地址和端口手动 SSH 登录一次，核验主机指纹后保存到 `known_hosts`。自动转发会复用 SSH 的登录方式。后续启动只运行下面这条命令。

```bash
python -m pip install 'redis>=5.2,<7'
python run_platform.py agent --config config.vehicle.json
```

使用 `ros2` 时，在能导入 `rclpy` 和 `sensor_msgs` 的环境里启动。已安装依赖的环境只需运行第二行。Agent 自动建立配置中的隧道，登录后终端会打印「已连接云端 Redis」与「等待开始任务」。如想验证 Redis，在该终端保持运行时另开终端执行：

```bash
python check_multihost.py redis --config config.vehicle.json
```

用车端浏览器打开 `agent.web_url`。先下发一辆背景车。验收顺序为收到任务、写入有效定位、看到「等待开始测试」、算法发出就绪信号、联仿启动、障碍物文件持续更新。结束任务后核对 `vehicles` 是否清空。

## 3. 算法的文件接口

| 配置项 | 默认路径 | 写入方 | 读取方 |
| --- | --- | --- | --- |
| `agent.live_state` | `run/ego.json` | 车端定位算法 | Agent |
| `agent.task_state` | `run/task.json` | Agent | 车端规控算法 |
| `agent.control_ready_file` | `run/control_ready.json` | 车端规控算法 | Agent |
| `agent.background_output` | `run/background.json` | Agent | 车端感知融合或规控算法 |

把上述配置项接入算法自己的文件读写。JSON 编码用 UTF-8。定位与就绪文件建议先写同目录的临时文件，再原子替换目标文件，保证 Agent 读到完整的一帧。将路径配置为不同文件。

### 上报自车定位

在 `live` 模式下，定位模块持续更新 `agent.live_state`。每条记录使用该帧实际定位采集时刻的 Unix 毫秒。下例的时间戳仅用于说明格式，运行时由算法填写。

```json
{
  "timestamp": 1796784600000,
  "position": {"latitude": 30.51456575, "longitude": 114.331905},
  "motion": {"speed": 5.8, "heading": 55.7, "steering_angle": null}
}
```

经纬度为 WGS84、单位为度。速度为 m/s。航向为正北顺时针的角度，正北为 0°，正东为 90°。转向反馈可以用 `null`。在任务等待上报和测试运行期间都要持续刷新定位。服务端根据 `freshness_ms` 检查过期和超前的时间戳，两台机器的系统时间要保持同步。

### 从任务文件收到任务，规控就绪后回执

任务有效时，`agent.task_state` 包含 `active`、`task_id`、`command_seq`、`desired`、`start`、`destination`、`vehicle_id`、`map_id` 和背景车设置。收到 `active=true` 且 `desired="ARMED"` 时，按照当前任务准备算法和路线。

规控模块真正就绪后，把当前任务的 `task_id` 和整数 `command_seq` 原样写进 `agent.control_ready_file`。每个任务写入自己的下发版本。

```json
{"task_id": "用当前任务文件里的 task_id 替换", "command_seq": 1}
```

Agent 收到匹配回执并成功上报定位后，会向配置的 `agent.web_url` 发送规控就绪请求。服务端确认后推进任务，任务文件中的 `desired` 会切到 `RUNNING`。没有当前任务或 Agent 断联时，任务文件内容为 `{"active": false}`。算法应以当前任务状态作为联仿数据使用条件。

### 读取障碍物

读取 `agent.background_output`，每次读到的是完整背景车辆快照。用 `task_id` 和 `command_seq` 与当前任务文件匹配，用 `seq` 去重，用 `timestamp` 检查时间有效性。背景帧的时间戳由服务端生成，单位为 Unix 毫秒。

| 字段 | 含义 |
| --- | --- |
| `vehicles` | 本帧的背景车列表，空列表表示当前没有可用障碍物 |
| `vehicles[].id` | CARLA Actor ID |
| `vehicles[].sumo_id`、`vehicles[].route_id` | SUMO 车辆 ID 和当前配置的路线，取决于帧来源 |
| `vehicles[].latitude`、`longitude`、`altitude` | 车辆位置，WGS84 经纬度，海拔字段可选 |
| `vehicles[].speed`、`heading` | m/s，正北顺时针角度 |
| `vehicles[].length`、`width` | 车身尺寸，单位米 |

收到空列表、定位数据过期、任务结束或网络断开时，算法按自己的超时逻辑清理旧障碍物。读取方每次重新打开文件，避免一直读到原子替换前的旧文件。

## 4. ROS2 和 CSV 模式

- ROS2 模式设置 `"source": "ros2"`，按车辆实际配置修改 `ros_topic`、`ros_speed_scale` 和 `ros_heading_offset_deg`。默认订阅 `/global_info` 的 `sensor_msgs/msg/Imu`。现有适配从 `orientation_covariance[0:3]` 读取纬度、经度和航向，从 `orientation.w` 读取速度，从 `angular_velocity.x` 读取转向反馈。其他消息结构需要首次适配到该格式，或者沿用 JSON 文件接口。任务、规控就绪和障碍物仍走同一组文件。
- CSV 联调设置 `"source": "csv"` 和 `"simulate_control_ready": true`，在 `agent.replay_csv` 填已有回放文件路径。Agent 会发模拟规控就绪信号。切回实车时把 `simulate_control_ready` 改回 `false`。迁移包以实车文件源为默认，自带程序和配置。
