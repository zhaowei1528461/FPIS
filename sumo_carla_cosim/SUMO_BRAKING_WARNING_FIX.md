# 修正紧急制动日志阈值

SUMO 1.23.1 在 `severity >= emergencydecel.warning-threshold` 时打印紧急制动日志。之前的 `1.1` 并不关闭日志，外部控制车辆的 severity 可以超过 1.1。

现已统一两个启动入口的日志参数，使用 `--emergencydecel.warning-threshold inf`，抑制有限 severity 的紧急制动日志，保留其他警告、错误、车辆运动与碰撞检测。没有修改 `decel`、`emergencyDecel`、主车控制、reward 或 cost。SUMO 自身 emergencyBraking 次数在同一条件分支计数，也会受该阈值影响；本项目没有使用此统计作为训练信号。

源码：https://github.com/eclipse-sumo/sumo/blob/v1_23_1/src/microsim/MSVehicle.cpp#L4665

将 `onsite_sumo_braking_warning_fix.zip` 复制到测试机 `~/ZW/dreamer_carla_sumo/`，先停止当前 Python 训练，再执行：

```bash
cd ~/ZW/dreamer_carla_sumo/sumo_carla_cosim
unzip -o ../onsite_sumo_braking_warning_fix.zip
```

随后在新的 Python 进程里重新运行原训练命令。无需重新运行 Dreamer 安装器，CARLA 2000/2010 服务可继续使用。只刷新网页无法更新 Python/SUMO 启动参数。

更新不会新增阈值或代码路径的启动打印。只连接已有外部 SUMO 服务时，客户端不会修改其启动参数。

真实 SUMO 回归测试通过：强制急刹产生 severity 43.44，旧阈值仍打印警告，新阈值不打印；其他 vType 参数警告保留，两次车辆速度与位置序列完全一致。本机实测版本为 SUMO 1.24.0；1.23.1 的触发条件按对应版本源码核实。
