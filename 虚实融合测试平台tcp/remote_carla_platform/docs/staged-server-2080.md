# 固定远程服务与网页任务流程

在 2080 保留一份固定部署。更新时使用同时包含车端和服务端的完整包，新旧目录可并存。车端 Agent 需要更新到支持任务下发阶段的版本。

## 服务端仅启动一条命令

停止同一端口的旧 Web 后台和旧 Worker。从平台目录启动：

```bash
conda activate zwenv
python run_platform.py server
```

默认运行 Web 和 CARLA–SUMO Worker，使用原先的 Redis 与 CARLA 地址。已经运行的 Redis 和 CARLA 会被复用。SUMO 由 Worker 在任务真正开始时启动。

如果希望在冷启动时也由一条入口命令拉起 Redis 或 CARLA，可在现有 `config.json` 中增加 `server` 节。启动命令必须对应实际安装路径。示例中的 CARLA 路径和 Redis 数据目录按 2080 的布局填写：

```json
{
  "server": {
    "redis": {
      "command": ["redis-server", "--bind", "127.0.0.1", "--port", "6379", "--appendonly", "yes", "--dir", "/home/hmx/ZW/nanhu-redis-data"],
      "startup_timeout": 20
    },
    "carla": {
      "command": ["/home/hmx/CARLA_0.9.15/CarlaUE4.sh", "-RenderOffScreen"],
      "cwd": "/home/hmx/CARLA_0.9.15",
      "startup_timeout": 60
    }
  }
}
```

Redis 数据目录需预先存在，并与已有 Redis 数据管理方式对应。服务退出后会停止由本次启动入口拉起的进程，先前已经在监听的 Redis 和 CARLA 可继续提供服务。

## 网页状态

| 用户操作和实际事件 | 网页任务状态 | 地图与仿真 |
|---|---|---|
| 点击“下发测试任务” | 等待上报自车位置 | 保留任务起点和终点 |
| 从车端收到属于当前任务的新鲜有效定位 | 等待开始测试 | 显示自车的位置、航向、速度。定位过期时重新等待定位 |
| 收到属于当前任务和下发版本的规控就绪信号 | 正在启动，随后进入测试运行中 | 建立自车镜像，启动 SUMO，生成并回传背景车 |
| 停止测试 | 正在停止，随后已停止 | 清理本次场景 |

网页会显示当前占用联仿的任务 ID 与状态。即使正在查看历史任务，也可以点击 **结束当前任务**。尚未启动联仿的任务会立即释放占用；已启动的任务等联仿 Worker 确认清理完后释放，即使车端已经离线。已结束任务仍可在历史任务中查询。

已有任务占用时，下发按钮会打开当前联仿任务。结束后可以再次下发。

用于提交测试的车端命令沿用 `agent --source csv`，实车用现有适配的 `agent --source ros2` 或 `agent --source live`。车端依旧运行在另一台机器，网页负责下发任务。

车端 Agent 连接 Redis 后会打印“等待开始任务”。网页下发时，终端打印任务 ID、下发版本、起终点和背景车数量，随后打印已成功发送的位置、速度和航向。规控就绪后终端同时打印背景车数量、Actor ID、SUMO ID、位置、速度和航向。首帧立即打印，后续各类数据最多每秒显示一次，Redis 收发仍按配置频率执行。

## 规控就绪接口

规控初始化完成后，通过接得到 Web 的现有 SSH 端口转发请求：

```http
POST /api/tasks/<task_id>/control-ready
Content-Type: application/json

{"vehicle_id":"VEHICLE_001","command_seq":1}
```

`task_id` 和 `command_seq` 必须使用当前任务的 `TASK_DISPATCH` 消息里的任务 ID 和版本号。位置尚未到来、已经过期、任务停止或信号不属于当前任务时，服务端会拒绝开始。规控只需在完成自身初始化后送出一次成功信号，传输重试可使用相同任务和版本。现有规控程序的具体回调接入尚待配置。

## 验收

先用已经跑通的 CSV 车端验收。车端 Agent 可在网页下发任务后再启动，便于观察“等待上报自车位置”和“等待开始测试”。

也可以在 2080 执行自动验收，脚本会在收到预览定位后发送模拟规控就绪信号，再验证背景车回传和停止：

```bash
python check_multihost.py smoke --scene cosim --count 1 --timeout 45
```
