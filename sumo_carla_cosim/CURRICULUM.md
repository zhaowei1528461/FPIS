# 右侧主环岛：500 个课程场景

主车在 CARLA 中为红色（`255,0,0`），背景车在 SUMO 和 CARLA 中统一为绿色（`0,255,0`）。配色也适用于原来的普通 `--request` 运行方式。背景交通在临时副本上改色，不修改原地图文件。

参照工作区 `gen_rou.py` 的车辆类型、随机交通和种子生成方式，新增独立的 `generate_curriculum.py`。本版本已生成数据，位于 `scenarios/nanhu_curriculum/`，不需要在 Ubuntu 再生成。共 500 个场景、1,500 个场景输入文件，以及 `manifest.json` 和 `route_catalog.json`。

## 从简单到困难

| 场景编号 | 阶段 | 初始背景车数量 | 持续车流总强度（辆/小时） |
| --- | --- | --- | --- |
| 1–100 | 空场路线练习 `warmup` | 0 | 0 |
| 101–200 | 稀疏交通 `easy` | 2 → 5 | 60 → 120 |
| 201–300 | 中等交通 `medium` | 6 → 10 | 140 → 260 |
| 301–400 | 密集交通 `hard` | 12 → 18 | 300 → 480 |
| 401–500 | 高交互交通 `challenge` | 20 → 28 | 520 → 760 |

各阶段内的初始车数和交通流总强度随编号逐渐增加；总流量分给四条入口车道，不是每条入口都施加表中流量。持续交通从仿真第 5–8 秒依次开始，到 180 秒结束。背景车限速 5 m/s；随阶段推进，跟车时间和最小间距缩短，驾驶差异和共用主车道路的概率增加。使用 SUMO 常规跟车和安全机制，不生成故障停车车。

初始 NPC 覆盖入口和环内车道；生成时用最大 NPC 尺寸再向四边各增加 0.5 米的 OBB 检查车间间隔，并在主车出生点附近保留保护区。该排序表示课程参数递增；实际驾驶难度应结合主车成功率、碰撞率和耗时评估。

## 10 类入口—出口路线

按地图平面方位命名。两组入口各含内、外侧车道，出口为西南、东北和西北方向。受当前 XODR 有向拓扑约束，形成 10 类有效路线：

| 主车入口 | 可训练的出口 | 类别名称 |
| --- | --- | --- |
| 东北内侧 | 西南、东北 | `northeast_inner_to_southwest`、`northeast_inner_to_northeast` |
| 东北外侧 | 西南、东北、西北 | `northeast_outer_to_southwest`、`northeast_outer_to_northeast`、`northeast_outer_to_northwest` |
| 西南内侧 | 西南、东北 | `southwest_inner_to_southwest`、`southwest_inner_to_northeast` |
| 西南外侧 | 西南、东北、西北 | `southwest_outer_to_southwest`、`southwest_outer_to_northeast`、`southwest_outer_to_northwest` |

每类路线有 50 个场景，每阶段每类有 10 个。路线类别按编号循环，避免一个阶段只见到一种入口。每场景小幅改变出生点和终点位置、交通分布、车型与种子。出生位置位于入口道路开始后 8–16 米，避开此前的边界出生位置。东北外侧至西北出口增加环内途径点，确保实际进入环岛。

主车输入仍为 CARLA 原始 XY，参见每个 `*.route.json` 的 `start`、`via` 和 `goal`；航向由对应车道计算。各场景在生成时都执行了现有 XODR A* 与平滑验证。[路线总览](reports/curriculum_routes.png)中的红点是出生点、绿色方块是终点。

全部课程路径限制最大曲率为 `0.25/m`。西北出口的 `4→6` 中心线有约 1.5 米的后退错位，因此对应请求启用局部连接平滑：保留 XODR 连接关系及所有锚点，修整连接附近 3 米内的采样，随后检查路径仍在原始相邻车道的可用范围内。原 XODR 文件未修改，普通请求默认不启用该处理。

## 运行现成场景

把补丁 `onsite_curriculum_500_fix.zip` 传到 Ubuntu 的 `~/zw/text_map/`。保持 `sumo_carla_cosim` 与 `nanhu_map` 相邻，在原目录覆盖即可：

```bash
cd ~/zw/text_map/sumo_carla_cosim && unzip -o ../onsite_curriculum_500_fix.zip
```

启动 CARLA 后，先验证一个有背景车的场景（第 101 个）：

```bash
python run_python_onsite.py --curriculum scenarios/nanhu_curriculum/manifest.json --start-scene 101 --episodes 1 --gui --follow --realtime --draw-path --output reports/course_smoke/results.json
```

从简单到困难顺序运行全部 500 个场景：

```bash
python run_python_onsite.py --curriculum scenarios/nanhu_curriculum/manifest.json --episodes 500 --gui --follow --realtime --draw-path --output reports/course_all/results.json
```

每回合同时切换 XY 主车路线、SUMO 背景配置和随机种子，重新生成全局路径并清空规控状态。控制台 `[SCENE]` 和报告都记录场景编号、阶段、路线类别和种子。碰撞或超时的场景会记录结果，随后继续下一场景。

从第 301 个开始运行密集交通阶段的 100 个场景：

```bash
python run_python_onsite.py --curriculum scenarios/nanhu_curriculum/manifest.json --start-scene 301 --episodes 100 --gui --follow --output reports/course_hard/results.json
```

只训练东北内侧进、西南出的路线，按课程难度顺序运行该类全部 50 个场景：

```bash
python run_python_onsite.py --curriculum scenarios/nanhu_curriculum/manifest.json --route-case northeast_inner_to_southwest --episodes 50 --gui --follow --output reports/course_ne_sw/results.json
```

`--route-case` 后可列多个类别。`--start-scene` 始终指原始场景编号；筛选后取指定编号及之后的匹配场景。数量不足或类别无效会报错，不会回绕到容易场景。未指定 `--episodes` 时只运行 1 个回合。`--curriculum` 与 `--request` 互斥。

输出目录中，每个 `scene_XXXX/episode_report.json` 保存该场景的完整逐帧记录及全局路径；总 `results.json` 保存轻量结果，每回合更新一次，避免积累 500 份轨迹到内存。中断后可以查看已完成场景，再用 `--start-scene` 从下一编号继续，使用同一输出目录时已经完成的其他场景文件会保留，总结果文件只包含本次运行的场景。

## 重新生成与独立验证

若要换种子生成另一套，指定新的输出目录：

```bash
python generate_curriculum.py --count 500 --seed 100 --output-dir scenarios/nanhu_seed100
python validate_curriculum.py --curriculum scenarios/nanhu_seed100/manifest.json
```

默认输出目录已有 manifest 时生成器会拒绝覆盖，保护已保存的场景。场景路径使用相对路径；载入时检查 XODR 和 SUMO 路网哈希，避免训练时混用地图。

无需 CARLA 的真实 SUMO 检查（会逐个运行所有场景 10 秒）：

```bash
python validate_curriculum.py --sumo-binary /opt/sumo-1.23.1/bin/sumo --output reports/course_validation.json
```

`--offline` 仅支持空场阶段，不会将忽略背景交通的回放算作带交通验证：

```bash
python run_python_onsite.py --curriculum scenarios/nanhu_curriculum/manifest.json --offline --episodes 10 --output reports/course_offline/results.json
```

本机已验证所有 500 个 XY 请求能完成 XODR 规划和平滑；检查全部配置、配色、初始间距和 SUMO 路线连接；使用 SUMO 1.24.0 将全部 500 个场景各运行 10 秒，0 警告、0 碰撞、0 传送。此检查只包含背景交通。目标机 SUMO 1.23.1 / CARLA 0.9.15 的完整物理回合和颜色显示需在目标机验证。场景数据与规控运行器已接入，Dreamer 的训练循环仍沿用后续算法接入步骤。

全套 72 项测试通过。10 类路线各选一个最终场景进行离线闭环，全部到达并停车，结果见 `reports/curriculum_final_offline/results.json`；这是运动学回放。固定种子下，背景车型映射不受 Python 字符串哈希遍历顺序影响，已加入跨进程回归检查。初始位置间距、地图哈希、筛选范围、逐回合绑定和三项连接平滑保护分支也有测试。
