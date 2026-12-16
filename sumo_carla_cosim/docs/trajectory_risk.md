# Nanhu 轨迹预测风险 cost

每个仿真 tick 先生成自车控制和规划，再用同一源帧的背景车辆计算风险，最后执行一次原有物理仿真。仿真后的真实碰撞、驶出道路覆盖 cost 为 1。风险只进入环境 cost，不改变动作、奖励、轨迹选择或控制。

## 计算链路

```text
本次实际跟踪路径 + 纵向规划时间轴 -> 自车未来轨迹
SUMO 速度/加速度 + 历史航向横摆率 + OpenDRIVE 拓扑 -> 背景车未来轨迹
TrajectoryRiskEvaluator.total_costs -> raw_risk
clip(reward.risk_cost_weight * raw_risk, 0, 1) -> 预测风险 cost
真实 collision/offroad 覆盖 -> info.cost -> Dreamer cost model
```

默认预测未来 0.1、0.2、…、1.5 秒，不含当前时刻。使用读到的全部背景车辆，不受 31 维状态里 6 辆邻车的编码数量限制。TTC 保留为诊断信息，不再与轨迹风险叠加。观测仍为 state(31) + route(32)。

原评估器的碰撞概率、伤害、Bayes/equality/maximin/ego 组合权重保持不变。其 chi-square(df=2) 尾概率使用数学恒等式 `exp(-distance_squared/2)`，独立环境因此只需要现有 NumPy，不增加 SciPy 依赖。相较 `1-cdf`，极小尾概率不会被减法舍入成 0；数值对照容差为浮点误差量级。无背景车时 raw risk 明确为 0。

## 背景车预测

镜像车不能依赖 CARLA 读到的零速度。速度、加速度来自 SUMO 当前状态；横摆率由相邻采样的地图航向差和真实时间差获得，跨 ±pi 时归一。首次观测为 0，同帧重复读取保留估计，消失后清理。每回合清空历史。非镜像车读取 CARLA 真实速度、加速度与角速度。

CTRA 使用稳定解析积分；减速到 0 后停止平移和转动。当前车道按位置、朝向及车辆宽度匹配；反向车道不参与匹配。预测仅沿当前车道与地图有向后继前进，分岔按 CTRA 外推位置和朝向评分选择单一路径，平分按车道键排序，不读取背景车 SUMO 预设路线。

车道中心几何采用连续切线插值；保留车辆当前横向偏置，把自由 CTRA 的横向趋势约束回车道，并限制在可容纳车宽的范围。收敛尺度为 `max(1, 当前速度) * lateral_relaxation_s` 米，按已经行驶的距离指数衰减，刹停后冻结位置和朝向。匹配使用 10 米网格索引。无匹配时保留自由 CTRA；道路末端、连接缺失或过大连接间隙时，从最后有效预测点连续接续 CTRA，并记录原因，不删除该车辆。

原 XODR 的厘米级反向采样尖刺会导致偏置法向翻转。预测专用副本清理长度不超过 0.35 米的局部反向尖刺（包含车道连接处），再以不超过 0.5 米间隔重采样；原始地图、全局路线与控制器几何均不修改。

分岔预测为单一意图近似，无法提前知道驾驶员尚未表现出来的出口选择。

## 自车预测

自车采用本次 `decision.path`，而非可能被拒绝的横向候选。纵向轨迹的时间、station、speed 经边界速度连续的插值后，定位到实际空间跟踪路径。短时复用使用已经选中的缓存路径。几何位置和速度一致；包围盒中心偏置只在风险计算边界转换，不改变控制器位姿。

空间路径末端后沿切线外推，不把预测点全部钳在终点。在参考终点控制器正常返回空路径时，使用 `endpoint_tangent` 外推。最终 `tracking_failure` 转移没有可用路径时，按已保持的有界转角、车辆轴距和本次纵向轨迹外推，标记 `control_hold`。这些外推均不增加控制或仿真 tick。

## 参数位置

`python_onsite/rl_config.py` 的 `RiskConfig` 提供默认值；可在实际使用的环境 JSON 中加入：

```json
"risk": {
  "horizon_s": 1.5,
  "dt_s": 0.1,
  "max_snap_distance_m": 5.0,
  "max_connection_gap_m": 2.0,
  "heading_weight_m": 2.0,
  "lateral_relaxation_s": 0.5
}
```

- `horizon_s`：风险预测时域，不得超过纵向规划时域。
- `dt_s`：采样间隔；时域必须是间隔的整数倍。
- `max_snap_distance_m`：初始车道匹配的最大距离，还需满足朝向和车宽条件。
- `max_connection_gap_m`：允许连接的最大车道端点间距。
- `heading_weight_m`：位置/航向评分中每弧度对应的距离权重。
- `lateral_relaxation_s`：自由 CTRA 横向趋势向地图约束收敛的时间尺度。

风险总权重继续在 `reward.risk_cost_weight` 调整，当前默认 0.5。各奖励权重和已有示例 JSON 未被本次修改覆盖。原 `risk_ttc_s` 留作旧配置兼容，已不参与 cost。

## 查看诊断

环境 `info.trajectory_risk` 和网页数据快照的同名字段包含：

- `raw_risk`、`weighted_risk`：最后一个执行 tick 的预测风险。
- `raw_risk_sum`、`weighted_risk_sum`、`executed_ticks`：本次 action_repeat 实际执行部分的累计值。真实碰撞/驶出道路覆盖后，最终 `info.cost` 可能大于预测风险累计值。
- `source_frame`、`transition_frame`、`source_time_s`：预测源帧与结果帧。
- `npc_count`、`map_matched_count`、`map_fallback_count`、`npcs`：车辆数量、选用车道和降级原因。
- `ego_source`：`tracking_path`、`cached_tracking_path`、`endpoint_tangent` 或 `control_hold`。
- `ego_extrapolated`：是否发生空间路径末端外推。

遇到非有限测量/预测时会报告车辆或阶段，不静默将风险替换为 0。

离线测试能验证数值与链路；实际 CARLA/SUMO 上仍需观察预测误差、地图降级比例和每步耗时。已有 replay 中的旧 cost 不会自动重算；评估新 cost 的训练效果应区分新旧数据。

## 覆盖到训练服务器

先将 `onsite_map_ctra_risk_fix.zip` 上传到服务器的 `~/ZW/dreamer_carla_sumo/`，再执行：

```bash
cd ~/ZW/dreamer_carla_sumo/sumo_carla_cosim
cp python_onsite/rl_config.py python_onsite/rl_config.py.before_ctra
unzip -o ../onsite_map_ctra_risk_fix.zip
```

压缩包中的 `rl_config.py` 保留本地当前的各奖励权重。如服务器另外调整过权重，将备份中 `RewardConfig` 的参数同步到更新文件。预测参数不配置时自动采用默认值，无需修改现有环境 JSON。此补丁不包含 Dreamer 数值异常捕获补丁。
