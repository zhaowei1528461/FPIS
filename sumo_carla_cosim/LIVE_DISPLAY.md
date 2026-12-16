# 实时显示全局路径、局部轨迹与转角

提供两个可组合的显示开关：

| 开关 | 显示位置 | 内容 |
| --- | --- | --- |
| `--draw-path` | CARLA 场景内 | 蓝色全局路径、橙色选中局部轨迹、紫色控制跟踪路径、车旁转角和速度文字 |
| `--dashboard` | 本机浏览器 | 全局/局部路径、自车与背景车位置、已驶过轨迹、前轮角数值及最近 30 秒指令曲线、速度与横向误差 |

浏览器面板只使用 Python 标准库和浏览器 Canvas，不需要安装 matplotlib、pygame 或 ROS。默认地址为 `http://127.0.0.1:8765/`，启动时自动打开浏览器；终端也会打印实际地址。面板数据大约每 100 毫秒刷新，关闭网页不影响仿真。

## 安装与运行

将 `onsite_live_display_fix.zip` 传到 Ubuntu 的 `~/zw/text_map/`，在已有目录内覆盖：

```bash
cd ~/zw/text_map/sumo_carla_cosim && unzip -o ../onsite_live_display_fix.zip
```

启动 CARLA 后，先选第 101 个场景运行一次，保持此前的 5 m/s 提速设置：

```bash
python run_python_onsite.py --curriculum scenarios/nanhu_curriculum/manifest.json --start-scene 101 --episodes 1 --config examples/python_onsite_speed_up.json --desired-speed 5 --gui --follow --realtime --draw-path --dashboard --output reports/live_scene/results.json
```

普通 XY 请求同样支持：

```bash
python run_python_onsite.py --request examples/nanhu_route_carla.json --config examples/python_onsite_speed_up.json --desired-speed 5 --gui --follow --realtime --draw-path --dashboard
```

500 个场景的原运行命令后增加 `--draw-path --dashboard` 即可，每回合自动更换全局路径并清空历史。

先做无需 CARLA 的实时运动学预览：

```bash
python run_python_onsite.py --curriculum scenarios/nanhu_curriculum/manifest.json --offline --episodes 1 --realtime --dashboard
```

离线 `--realtime` 会按仿真步长播放，便于观察；未加该参数时离线回放会尽快运行。带背景交通的课程场景仍要求真实 SUMO/CARLA。

## 路径、坐标和转角含义

- **蓝色全局路径**：本回合 XODR A* 和平滑后的完整参考线。
- **橙色选中局部轨迹**：本次 Frenet 轨迹筛选中选中的时域轨迹，默认规划时域 5 秒，面板显示实际配置的时域。
- **紫色控制跟踪路径**：控制器用于横向跟踪的空间路径，和时域轨迹用途不同。
- **红色已驶过轨迹**：自车实际位置的历史记录；红色车辆箭头表示自车当前位置和朝向。
- **绿色车辆**：当前接入规控的背景车辆位置和包围盒。

面板坐标统一为 CARLA 原始 `x,y`，输入的负 y 不需要再取反。内部 map 到 CARLA 的转换在显示边界执行一次。全图、随车按钮切换观察范围，滚轮缩放，拖动平移。

新版网页直接从当前 XODR 绘制灰色车道面、道路轮廓和虚线中心线，路径与车辆叠加在底图上。`全图` 显示整张地图（包含两处环岛），`路径` 放大当前全局路径，`随车` 跟随自车。地图通过只读 `/api/map` 在页面加载时获取一次，每回合切换路径时不重复解析地图。普通入口与强化学习入口均使用各自实际加载的 XODR。

地图预览：`reports/nanhu_map_dashboard.png`；随车预览：`reports/nanhu_map_follow.png`。它们来自离线运动学数据，已在真实浏览器核对 63 条车道与路径坐标、按钮切换和随车居中。

右侧增加“强化学习 · 每帧策略推理耗时”：显示最近一次有效观测对应的策略调用耗时（ms）、输入帧号、训练/评估阶段、环境批次大小，以及最近 30 秒曲线。两环境合批显示整批的延迟，不按环境数除以 2；评估复用单个环境时显示批次 1。随机预填与普通规控没有 RL 计时，显示等待数据。

计时覆盖完整 `agent.policy` 调用，包含观测处理、状态估计、策略输出和结果同步，排除训练更新、联仿 tick、Python 规控和显示数据传输。异步数组会等待计算完成；首次调用可能包含 JIT 编译/初始化。每次调用更新当前值，曲线最多 20 Hz、有界 600 点，并在回合重置时清空。界面预览 `reports/policy_inference_dashboard.png` 使用离线 NumPy 测试策略，其数值不代表 Dreamer/GPU 性能。

右侧转角信息有明确区分：

| 显示项 | 单位与方向 | 含义 |
| --- | --- | --- |
| 前轮控制指令 | 度，左正右负 | 规控输出的前轮等效转角，橙色曲线记录该值；不是方向盘转角 |
| CARLA steer | 无量纲，范围 -1 至 1，右正 | 本帧发送的归一化转向命令 |
| 左/右前轮物理角 | 度，保留 CARLA API 原始符号 | 当前帧分别读取的物理轮角；不强行与指令符号合并 |

使用 CARLA 0.9.15 的 [`get_wheel_steer_angle`](https://carla.readthedocs.io/en/0.9.15/python_api/#carla.Vehicle) 读取 FL/FR；该 API 返回物理角度。当前帧测量反映此前已执行控制的响应，新指令作用于下一仿真步。离线模式或接口不可用时显示 **N/A**，不会用指令冒充测量。启用任一显示开关时，物理模式的逐帧报告还会保存 `steering` 字段。

急停、无有效轨迹或回合结束时清空当前局部线；历史曲线保留供观察。CARLA 局部线和车旁文字采用短寿命刷新，全局线低频刷新。曲线以最多 20 Hz 采样保留最近 30 秒、最多 600 点；驶过位置最多保留 1,000 点，换回合清空，适用于连续课程运行。

## 显示与连接

自动浏览器没有打开时，在运行仿真的同一台 Ubuntu 电脑访问终端打印的地址。端口被占用可添加 `--dashboard-port 8766`，或使用 `--dashboard-port 0` 自动选空闲端口。不希望自动打开浏览器时添加 `--no-open-browser`。

面板只监听本机回环地址，页面只能读取显示数据，不提供车辆控制接口。仿真程序退出后服务会关闭，已打开页面保留最后画面并显示连接断开；没有追加一个阻塞训练结束的等待窗口。

## 验证范围

已有 CARLA 绘制接口的坐标、颜色、刷新寿命与轮角缺失测试；纯 Python 测试覆盖坐标转换、轨迹来源、每回合清空、有界历史、较小步长下的 30 秒窗口、HTTP 只读与路径隔离、离线回调不改变运动结果。真实浏览器已核对路径、转角数字、图表和页面加载，预览见 `reports/live_dashboard_preview.png`。

命令行启用面板的离线回合已到达终点，期间通过 HTTP 持续读到了局部计划与转角。实际 CARLA 3D 显示效果和物理轮角数值仍需在目标机验证。
