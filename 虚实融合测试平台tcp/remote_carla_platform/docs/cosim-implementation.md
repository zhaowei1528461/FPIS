# CARLA–SUMO 接入实施计划

- [x] 为每个任务从南湖 SUMO 配置导出仅含车型和路线的临时场景。已用真实 SUMO 验证车流数量和离场补充。
- [x] 复用 SimulationSynchronization 单步推进两个仿真器。真实 SUMO 加替身 CARLA 世界已验证外部自车速度和 Actor 清理。
- [x] 给 Redis 帧增加场景来源和 SUMO 车辆 ID，并更新双机验收脚本。
- [ ] 在 2080 上使用真实 CARLA、Redis 和车端 CSV 执行 0 辆和 1 辆验收。
