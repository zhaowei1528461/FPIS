# 初始化碰撞与相机时机修复

现象：SUMO、GUI 和 TraCI 已统一为 1.23.1，但回合在主车几乎未移动时结束；记录只有 `other_actor: 0`，无法确定碰撞对象。用户反馈尚未看到主车进入场景。

已确认的代码问题：原碰撞传感器在落地预热前启用，预热期间的事件也会让驾驶循环立即判碰撞；相机只在碰撞检查通过后才跟随主车。这个机制足以解释“还没看到车就退出”，但不足以认定物理接触一定来自地面，需靠新诊断确认。

修复内容：

- 生成物理主车前，先启用 CARLA 同步时钟与物理子步，避免等待 SUMO 启动时主车在异步世界里自行落下。
- 使用 CARLA 当前道路 waypoint 的高度计算出生 Z，保持原有默认 0.5 米初始高度余量；原路径 XY 不被替换。
- 主车生成后立即跟随相机，预热时也更新相机；`--realtime` 同样作用于预热阶段。
- 持续制动并检查落地稳定性：至少 1 秒初始化，最后至少 3 个样本速度、Z、俯仰和侧倾稳定；默认最多 3 秒。不能稳定时明确返回 `spawn_not_settled`，不会进入驾驶循环冒充正常。
- 初始化接触放入 `initialization_collisions`；驾驶接触放入 `collisions`，按传感器事件的 frame 分类，避免异步迟到的预热事件被算作驾驶碰撞。
- 初始化与其他车辆/行人的接触返回 `spawn_collision`。驾驶阶段保留所有碰撞，包括 actor ID 为 0 的事件。没有用 ID=0 过滤掉未知静态接触。
- 每条碰撞记录新增对象类型、冲量向量/模长、时间、事件帧对应的自车姿态；初始化样本和驾驶 trace 加入 Z、速度、roll、pitch。退出时恢复生成主车前的时钟设置。

CARLA 的碰撞传感器也会通过虚拟 actor 表示静态元素，因此仅凭 ID 不足以区分地面、墙或其他静态几何。参考 [CARLA 0.9.15 碰撞传感器说明](https://carla.readthedocs.io/en/0.9.15/ref_sensors/#collision-detector)。

## 更新方式

把 `onsite_spawn_collision_fix.zip` 放在 `~/zw/text_map/`，直接覆盖现有目录内文件：

```bash
cd /home/aaa/zw/text_map/sumo_carla_cosim
unzip -o ../onsite_spawn_collision_fix.zip
python run_python_onsite.py --gui --follow --realtime --draw-path --episodes 1
```

该补丁同时包含前一次 SUMO 兼容修复，保留当前项目文件夹即可。

正常完成初始化后应出现 `[EGO ready] frame=...; initialization_contacts=...`。如果仍退出，检查 `reports/python_onsite.json` 的 `status`、`initialization`、`initialization_collisions`、`collisions`；对象类型及冲量用于继续定位真实物理接触。

可选 `--settle-timeout 5` 给初始化更长时间；`--spawn-clearance` 默认 0.5 米。不要在未查看诊断时随意提高出生高度，避免增加落地冲击。

本机无 CARLA API，本次验证覆盖初始化状态机、迟到事件分类、ID=0 驾驶碰撞保留及语法检查，目标机物理初始化仍需复测。

另外覆盖清理异常时恢复时钟、独立清理各资源，以及传感器关闭后迟到驾驶碰撞覆盖成功状态；相关 10 项初始化回归测试通过，已完成独立代码审查。
