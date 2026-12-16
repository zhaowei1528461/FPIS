# moveToXY 参数兼容修复

触发报错：`MoveToXY vehicle should obtain: edgeID, lane, x, y, angle and optionally keepRouteFlag.`

该报错说明服务端拒绝了该命令的参数数量。新版 Python TraCI 的 `moveToXY()` 即使没有显式传入 matchThreshold，仍会在底层发送该字段；部分旧服务端只接受不含该字段的格式。仅查询命令行 `sumo --version` 不能确定 `--gui` 实际启动的 SUMO-GUI 来自哪一份安装。用户报告命令行版本为 1.23.1，目标机实际 GUI 服务端版本和 TraCI 路径尚待启动日志确认。

本次修改：

1. 将有效的 `SUMO_HOME/tools` 放在 Python 搜索路径最前面。
2. 只在识别到上述旧版参数数量错误时，发送保留 keepRoute=2 的六字段格式；其他 TraCI 错误继续报出。
3. 按连接缓存已确认的旧格式，后续帧不再重复发送会被拒绝的格式；新回合的新连接重新检测。
4. 启动时输出 `[SUMO runtime]`：实际服务端版本、实际选中的二进制路径、TraCI 路径，并在正常回合报告中保存。

参考 [SUMO 官方 Python TraCI 文档](https://sumo.dlr.de/docs/TraCI/Interfacing_TraCI_from_Python.html)，其中说明多版本环境可能导入错误库，应检查 `traci.__file__` 与 Python 搜索路径。

## 应用小补丁

把 `onsite_sumo_compat_fix.zip` 放到 `~/zw/text_map/`，保留当前项目目录，在终端执行：

```bash
cd /home/aaa/zw/text_map/sumo_carla_cosim
unzip -o ../onsite_sumo_compat_fix.zip
python run_python_onsite.py --gui --follow --realtime --draw-path --episodes 2
```

补丁直接覆盖文件，不移动整个文件夹。若仍有问题，查看新的 `[SUMO runtime]` 日志，并检查：

```bash
command -v sumo sumo-gui
sumo --version
sumo-gui --version
python -c "import traci; print(traci.__file__)"
echo "$SUMO_HOME"
echo "$SUMO_BINARY"
echo "$GUISIM_BINARY"
```

验证：本机全部 46 项测试通过；使用真实 SUMO 1.24.0 测试默认格式和六字段格式均成功更新位置（旧服务端拒绝响应由测试模拟）。尚未在目标机 SUMO-GUI/CARLA 组合上复测，不能把本机格式验证当成目标机完整联仿已通过。
