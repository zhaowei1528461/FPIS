# 地图重建崩溃与并行环境清理修正

日志显示 CARLA 服务在地图重建阶段发生 Signal 11 / Segmentation fault，最后输出为 OpenDriveMap 行人导航网格生成；Python 的 60 秒超时和 SUMO peer shutdown 随后出现。没有服务端原生调用栈，尚不能证明段错误就是损毁车辆订阅造成的。

本次修正：

- 当前世界与请求 XODR 内容一致时复用世界，reset 只重置本回合车辆、传感器和规控，不再每回合重新生成地图。比较包含实际 XODR 内容，不仅比较地图名称；地图不同仍重新生成，不跨服务器共享缓存。
- 新生成地图关闭 `enable_pedestrian_navigation`，当前训练只有车辆，不使用行人导航。道路碰撞网格继续保留。
- 并行 worker 正常关闭时先执行远端环境 `close()`，再停止进程；异常调用也先尽力清理环境，保留原始异常。现有环境 close 会停止和销毁 IMU/碰撞传感器，再清理车辆、联仿映射及 SUMO。
- 关闭从未使用的 worker 不会额外创建环境，重复关闭不会重复销毁资源。
- 不通过延长超时或返回虚假 transition 来掩盖已经崩溃的 CARLA。操作系统直接杀进程或服务已经离线时，Python 不能保证远端清理成功。

CARLA 0.9.15 参数说明：https://carla.readthedocs.io/en/0.9.15/python_api/#carla.OpendriveGenerationParameters

安装步骤：先停止当前训练和旧的两个 CARLA 服务，清除上次进程留下的世界状态。将 `onsite_world_reuse_cleanup_fix.zip` 复制到测试机 `~/ZW/dreamer_carla_sumo/` 后执行：

```bash
cd ~/ZW/dreamer_carla_sumo/sumo_carla_cosim
unzip -o ../onsite_world_reuse_cleanup_fix.zip
python install_dreamer_env.py --dreamer-root ../dreamer_huifang_10_21
```

补丁保留 examples 配置、500 场景数据、训练日志和模型文件。安装器备份后按已识别代码片段合并 Dreamer 的 parallel.py，不覆盖 actor/critic。此次需要运行安装器，否则只会更新地图加载，不会更新 worker 清理。

在 CARLA 目录的两个终端分别重新启动：

```bash
./CarlaUE4.sh -RenderOffScreen -nosound -quality-level=Low -carla-rpc-port=2000
./CarlaUE4.sh -RenderOffScreen -nosound -quality-level=Low -carla-rpc-port=2010
```

然后运行原训练命令；恢复已有模型可追加 `--run.from_checkpoint /原日志目录/checkpoint.ckpt`。没有新增阈值或代码路径的启动打印。

验证：118 项联仿测试、18 项 Dreamer 接口/生命周期测试通过，包含模拟 CARLA 客户端连续 30 次地图加载只生成一次、变更地图重新生成、关闭行人导航参数、真实子进程正常/异常清理、双进程自行车交互和安装器升级。模拟客户端测试不等于实际 CARLA 压力测试；目标机需要连续运行多个回合，检查是否还出现地图重复构建或原生段错误。如仍崩溃，需要对应服务的 Saved/Logs 日志与 native crash backtrace 定位。
