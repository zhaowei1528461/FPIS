# 基于 XODR 的全局规划

全局规划入口是 `plan_global_route.py`，核心在 `global_planner/`。拓扑和几何只读取 `carla_huandao_map1.xodr`，不读取 SUMO 路网，也不需要启动 CARLA、SUMO 或 ROS。核心只使用 Python 标准库，可在联仿环境中直接执行。

## 运行

进入解压后的 `sumo_carla_cosim`：

```bash
python plan_global_route.py --request examples/nanhu_route.json --output-dir routes/nanhu
```

地图默认从相邻 `nanhu_map` 目录读取，也可显式传入：

```bash
python plan_global_route.py --xodr ../nanhu_map/carla_huandao_map1.xodr --request examples/nanhu_route.json --output-dir routes/nanhu
```

可选 `--plot` 导出路径和曲率预览图，该选项需要 matplotlib；规划本身无需安装它。包中已附带本机生成的 `routes/nanhu/route_preview.png`。

## 起点、终点、途径点

推荐先使用明确的 OpenDRIVE 道路与车道位置：

```json
{
  "input_frame": "map",
  "start": {"road_id": "13", "lane_id": -1, "s": 1.0},
  "via": [{"road_id": "3", "lane_id": -1, "s": 4.0}],
  "goal": {"road_id": "46", "lane_id": -1, "s": 15.0},
  "settings": {"spacing": 0.5, "max_deviation": 0.35}
}
```

`via` 可包含多个点，按列表顺序逐个经过；无途径点时可省略或设为空列表。这里的 `s` 是 **XODR 道路参考线的绝对 s**，不是 SUMO 车道位置，也不是输出全局路径的累计里程。对于正号车道，行驶过程中的 road s 通常递减。

也支持位置输入，例见 `examples/nanhu_route_xy.json` 和 `examples/nanhu_route_carla.json`：

```json
{
  "input_frame": "map",
  "start": {"x": 133.33, "y": 116.3},
  "via": [],
  "goal": {"x": 119.7, "y": 71.9}
}
```

上面是格式示意，精确可运行坐标以包内示例为准。可选 `yaw` 用于在相邻车道间区分行驶方向。`map` 输入的 yaw 单位为弧度，`carla` 输入的 yaw 单位为度。每个点也可单独指定 `frame`。位置点会投影到驾驶车道中心线，并在结果 `anchors` 中记录投影误差；默认最大投影距离 5 米，超出会报错。路口或相邻车道存在歧义时，应提供航向，或直接指定 road/lane/s。

## 算法

1. 读取 road、laneSection、驾驶车道、车道宽度及 laneOffset，按行驶方向生成车道中心线。
2. 只按 road/link、车道 predecessor/successor，以及 junction/connection/laneLink 建立有向连接，处理连接端的 contactPoint。不按空间距离猜测通路。
3. 在各输入点处拆分图边，依次对 start → via1 → … → goal 执行 A*，欧氏距离作为启发函数，中心线长度及连接间隙作为代价。允许沿合法环路到达同一车道前方或后方位置，不允许逆行抄近路。
4. 拼接搜索到的车道中心线，包括路口连接道路。固定起终点和途径点，最小化中心线偏差与二阶变化，去除折线参考线的细小抖动，再拟合 C2 自然三次样条。
5. 按近似弧长等距采样（默认 0.5 米），保留途径点，因此途径点附近及末尾可能出现更短的间隔。计算连续展开的 yaw、有符号 kappa 和实际输出折线累计 s。
6. 对密集验证点及最终导出点检查偏离、中心线宽度余量、前进方向及可选曲率限制；不满足时降低平滑强度或加密控制点，仍不满足则报错。

车道方向及连接端解释参考 [ASAM OpenDRIVE 规范](https://www.asam.net/fileadmin/Standards/OpenDRIVE/ASAM_OpenDRIVE_BS_V1-7-0.html)。当前地图全部为 line 参考线；还实现了 arc 和 spiral。poly3、paramPoly3、border 宽度表示、singleSide laneSection 和双向驾驶车道不在本版本支持范围内；不支持的几何会明确报错。

## 输出数据契约

| 字段 | 含义 |
| --- | --- |
| `x,y,z` | XODR 本地 map 坐标，米，右手系；包含 header/offset（若存在） |
| `yaw` | 相对 +x 的航向，逆时针为正，弧度；沿路线展开，可能超出 ±π |
| `kappa` | 相对行驶方向的有符号曲率，1/米 |
| `s` | 当前全局路径从 0 起累计的二维弦长，米，递增 |
| `road_id,lane_id,section` | XODR 道路 ID、带正负号的车道 ID、从 0 起的 laneSection 索引 |
| `road_s` | 对应车道投影处的 XODR 道路 s，米 |
| `lane_width` | 对应处车道宽度，米 |
| `lane_key` | `road_id:section:lane_id`，避免跨 road 混淆同名车道 |

`global_route.json` 的版本为 `global_path/1.0`，含地图 SHA256、坐标约定、输入、投影后的锚点、road/lane 搜索序列、异常地图连接、平滑诊断和完整点序列。`anchors` 保存每个请求点的精确车道身份，`smoothing.anchor_point_indices` 指向对应输出点；若多个锚点重合并共用一个输出点，该点的车道身份采用后一个锚点。

`global_path.csv` 包含完整字段，供后续上游/规控接口使用。`global_path_xy.csv` 只包含 `x,y`，与现有 `getWaypointFromCSV()` 的两列读取格式一致。当前规控代码读取路径仍固定为 `src/planning_wl/conf/RoadPoint.csv`，本次没有替换该文件，也没有将新路径自动接入控制器。

CARLA 与本规划器的转换必须在桥接边界做一次：

```text
X_map = X_carla
Y_map = -Y_carla
yaw_map_rad = -yaw_carla_deg × π / 180
```

输出到 CARLA 绘制或放置车辆时反向转换。路径与自车、障碍物的坐标原点、Y 符号、航向单位必须相同。旧 `Callback_carla_ego()` 对数组第 2 项按 CARLA 航向“度”取负再换算弧度，而对第 0/1 项 XY 不做转换；后续桥接时需要发送 map 系 XY 和原始 CARLA 航向度，或统一修改接收接口，不能将 map 弧度再次交给该旧字段转换。

## 可选 ROS2 发布

在安装并 source ROS2 的终端中：

```bash
python publish_global_route_ros2.py --route routes/nanhu/global_route.json
```

默认向 `/planning/global_route` 发布 `nav_msgs/Path`，frame_id 为 `map`，以 yaw 四元数携带方向；1 Hz 重发并使用 transient-local QoS。可通过 `--topic` 改名。Path 只携带位姿，kappa、s 和车道元信息保留在 JSON/CSV 中。

旧 `/global_path` 是规控的输出话题，旧 `veh_interfaces/Datarecord` 只有 101 点固定数组，不应直接将整条新路线塞入。此发布器提供后续联调入口，旧规控尚无对应订阅；本机缺少 ROS2，发布器仅做了语法检查，尚未实测 ROS2 通信。

## 结果与限制

南湖示例从 road 13、途经 road 3、到 road 46，搜索结果为 `13 → 17 → 3 → 69 → 55 → 65 → 54 → 46`。附带的结果和图可查看本机实际输出。本次检查发现 XODR 声明 `21:0:-1 → 43:0:-1` 连接，但其中心线端点存在约 15.92 米间隙；默认拒绝跨越该连接，列入 `map_diagnostics.rejected_connections`。需要检查 XODR 原始连接或几何，不能仅扩大阈值来认定道路可行。

本机离线实跑结果：约 264.504 米、532 个点，密集与最终导出采样点的最大中心线偏离约 0.322 米，最大绝对曲率约 0.1246 /米。独立包全部 23 项测试通过；map 坐标和 CARLA 坐标两份示例得到相同道路序列。另有独立代码审查，补测并修复了道路边界车道选择、最终导出点校验、共同道路端点车道身份三处问题。

默认车辆宽 1.8 米、边界余量 0.2 米，最多允许相对原中心线偏离 0.35 米，可在 settings 修改 `vehicle_width`、`margin`、`max_deviation`。平滑强度由 `smoothing_weight` 控制（默认 100），会自动回退；`max_curvature` 可选。走廊检查和曲率限制均为采样检查，不等同于连续曲线极值证明、车辆完整包络检查或转向动力学验证。

当前参考线用于全局几何规划，不负责动态障碍物避让、速度规划或实时换道。尚未验证 CARLA 场景中的路径绘制和 ROS 控制闭环。完整测试：`python -m unittest discover -s test -v`。
