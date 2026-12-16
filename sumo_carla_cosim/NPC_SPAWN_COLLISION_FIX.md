# 背景车出生位置碰撞修正

用户日志明确显示 `Spawn failed because of collision at spawn position`，因此直接原因是 CARLA 拒绝创建镜像，并非奖励异常或车型映射失败。日志本身没有给出碰撞对象，不能断言运行中所有碰撞都来自同一种原因。

已复现并修正的机制：旧代码先将一批新车创建在各自道路位置上方 25 米，直到这一批创建结束才统一移回路面。同批车辆的临时出生包围盒可能重叠，导致后续车辆被拒绝。修正后每辆车创建成功便同步关闭物理并放到原定 SUMO 位置，再处理下一辆车。没有新增仿真 tick，不修改最终坐标、车型、随机种子或交通场景。

## 失败处理

- 只有明确的出生碰撞错误会改用道路位置上方 50、75 米的临时高度有限重试；同一辆车总共最多尝试 3 次，成功后仍放到原定路面位置。
- 配置/放置命令单独检查返回错误。CARLA 0.9.15 的服务端不会将 SpawnActor.do_after 子命令的错误传播到创建结果，因此不能只看 spawn 返回的成功。
- 已创建但配置失败的车辆按 actor ID 回滚销毁；回滚失败保留 actor ID 与原始错误，并继续追踪该 ID，在退出清理时再次尝试销毁。普通关闭清理也按 ID 销毁，避免第一次 tick 前的旧快照跳过新车。
- 网络连接、车型等非碰撞错误不会被当作碰撞无限重试。无法恢复的缺车回合继续报错，不删除报错条件，也不静默漏掉背景车继续训练。
- 初始化期间累计的创建失败会在 reset 返回首帧之前检查，不再延迟到第一步策略动作才报出。

同步层错误现在包含 SUMO 车辆 ID、SUMO 类型、车辆类别、CARLA blueprint、预定坐标/航向、失败阶段和 CARLA 原始消息。正常的完整回合不增加诊断打印。Session 检测到失败时补充场景 ID、seed、episode、CARLA 地址端口以及 reset/advance 阶段。

CARLA 服务端行为参考：[0.9.15 CarlaServer.cpp](https://github.com/carla-simulator/carla/blob/0.9.15/Unreal/CarlaUE4/Plugins/Carla/Source/Carla/Server/CarlaServer.cpp#L2309)。

## 部署

停止训练，把 `onsite_npc_spawn_collision_fix.zip` 放入 `~/ZW/dreamer_carla_sumo/`：

```bash
cd ~/ZW/dreamer_carla_sumo/sumo_carla_cosim
unzip -o ../onsite_npc_spawn_collision_fix.zip
```

随后使用原训练命令。补丁包含前面的终端速度和曲率/停车奖励修改，不覆盖 examples JSON、500 场景数据或模型，也不改变 start_scene。无需重新安装 Dreamer 适配器。

验证：172 项联仿测试、7 项实际 Dreamer 适配器测试通过；10 项创建机制测试在 Python 3.8 下通过。独立审查发现的回滚资源追踪和异常上下文问题已通过回归测试修正并复查。

本机通过模拟 CARLA RPC 复现临时高度碰撞，包含创建后放置、有限重试、非碰撞错误、配置失败回滚、旧快照清理和诊断上下文测试；真实服务器上的具体碰撞对象与连续多回合表现仍需目标机验证。如果仍报错，请保留新的 `SUMO NPC mirror spawn failed` JSON 和完整异常。
