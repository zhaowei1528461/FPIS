# 道路底图和 SUMO 紧急制动日志

将 `onsite_map_display_fix.zip` 复制到测试机 `~/ZW/dreamer_carla_sumo/`。
停止当前 Python 训练后，执行：

```bash
cd ~/ZW/dreamer_carla_sumo/sumo_carla_cosim
unzip -o ../onsite_map_display_fix.zip
```

然后使用原命令重新启动训练，浏览器按 Ctrl+F5 强制刷新。此次更新只涉及联仿项目，无需重新运行 Dreamer 安装器；现有 2000、2010 两个 CARLA 服务可以继续使用。

网页增加 XODR 驱动车道底图，包括灰色车道面、轮廓和虚线中心线，与全局路径、局部轨迹、自车和障碍物使用一致的 CARLA 原始 x/y。

- 全图：显示完整道路网络，包括两处环岛。
- 路径：聚焦本回合的全局路径。
- 随车：以主车为中心观察附近道路和局部规划。

底图只在网页加载时获取一次，不随每帧状态重复传输。

SUMO 紧急制动日志现已改为 `--emergencydecel.warning-threshold inf`。之前的 `1.1` 只提高触发阈值，severity 大于 1.1 时仍会打印，并非关闭开关。此次修正不改动车辆实际制动参数；其他警告和异常仍正常显示。
源码依据：https://github.com/eclipse-sumo/sumo/blob/v1_23_1/src/microsim/MSVehicle.cpp#L4665

验证：112 项联仿测试通过；本机 SUMO 1.24.0 接受该日志参数并完成实际仿真；真实 Chrome 中验证全图、路径、随车视角和 63 条车道，截图位于 `reports/nanhu_map_dashboard.png` 与 `reports/nanhu_map_follow.png`。目标机 SUMO 1.23.1/CARLA 0.9.15 尚需重启训练验证。
