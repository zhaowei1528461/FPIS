# 使用 XY 设置出生点、途径点和终点

默认请求文件为 `examples/nanhu_route_carla.json`。填写 CARLA 场景里的原始坐标，单位米，负的 y 直接保留，不需要填写道路编号、车道编号或道路里程：

```json
{
  "input_frame": "carla",
  "start": {"x": 127.57044912375478, "y": -112.58905348148718},
  "via": [
    {"x": 58.52328874976667, "y": -73.17094912210304}
  ],
  "goal": {"x": 119.75363911572205, "y": -72.46371663355248}
}
```

`start` 是自车出生点；`via` 是按行驶顺序排列的途径点，可添加多个，或设为 `[]`；`goal` 是终点。示例文件还带有平滑、采样间距等 `settings`，修改坐标时可保留它们。

出生位置使用填写的原始 x、y，Z 从 CARLA 道路获取并增加落地高度；未填写航向时使用规划道路方向。可在 `start` 中添加 `"yaw": 90`，表示 CARLA 的角度制航向。出生点应位于可行驶车道内，远离地图边缘；CARLA 最近道路投影超过 2 米时会报错。控制台输出 `[SPAWN XY]`，报告中的 `spawn` 记录实际生成坐标和距参考线的距离。

全局规划将起点、途径点、终点匹配到 XODR 车道中心线，按顺序通过各匹配点，再平滑连接。偏离中心线的途径点会投影到中心线，匹配结果见 `global_route.json` 的 `anchors`。出生点本身不会被悄悄替换成投影位置。接近多条车道时，可给相应点增加 `yaw` 帮助选择方向；超出 `settings.max_snap_distance` 的点会被拒绝。

## 运行

启动 CARLA 后，在 `carla_0915` 环境运行：

```bash
cd ~/zw/text_map/sumo_carla_cosim
python run_python_onsite.py --request examples/nanhu_route_carla.json --gui --follow --realtime --draw-path --episodes 1
```

每回合重新读取请求文件、生成全局路径、清空控制器状态。多个回合可以轮流使用不同请求：

```bash
python run_python_onsite.py --request examples/nanhu_route_carla.json examples/my_second_route.json --gui --follow --episodes 2
```

只生成全局路径，或先做离线运动学验证：

```bash
python plan_global_route.py --request examples/nanhu_route_carla.json --output-dir routes/nanhu_xy
python run_python_onsite.py --request examples/nanhu_route_carla.json --offline --episodes 1
```

输出全局路径及规控内部仍使用统一的右手 `map` 坐标（`x_map=x_carla, y_map=-y_carla`），由适配器自动转换。`global_path_xy.csv` 也是此 map 坐标；读取输出时以 `global_route.json.coordinate_frame` 为准。无需修改 SUMO 路网偏移或手动给请求中的 CARLA y 取反。

如果手中坐标来自 XODR，使用 `"input_frame": "map"`，参考 `examples/nanhu_route_xy.json`；map 航向单位为弧度。未指定 `input_frame` 的旧请求仍按 map 解释，旧道路编号格式也保留兼容。离线回放与 CARLA 使用同一出生点解析逻辑。

## 更新与验证

将 `onsite_xy_input_fix.zip` 传到 Ubuntu 的 `~/zw/text_map/`，在现有目录内覆盖文件；不必删除运行目录：

```bash
cd ~/zw/text_map/sumo_carla_cosim && unzip -o ../onsite_xy_input_fix.zip && python run_python_onsite.py --gui --follow --realtime --draw-path --episodes 1
```

本机 63 项测试通过，包括原始 XY 出生、两种坐标系、显式航向、离线出生一致性和多个有序 XY 途径点。新默认请求的离线回合 798 步到达并停车，最大绝对横向误差 0.240 米。这是运动学验证；CARLA 物理出生及此前静态接触问题仍需在目标电脑实测。
