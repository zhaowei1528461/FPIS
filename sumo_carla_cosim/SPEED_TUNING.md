# 提高环岛内的行驶速度

当前默认期望速度是 4 m/s（14.4 km/h）。除此之外，规控还对前方曲率计算速度上限：`sqrt(横向加速度参数 / 平均绝对曲率)`，再经过现有平滑和 1.1 系数处理。原来的紧弯/中等弯道/缓弯参数分别为 0.5、0.6、0.7 m/s²。因此只设置 `--desired-speed 6`，弯道里仍可能受到原曲率限速。

现在三个弯道参数可通过配置设置，默认值保持原行为。新增 `examples/python_onsite_speed_up.json`：

| 参数 | 默认值 | 提速配置 | 含义 |
| --- | --- | --- | --- |
| desired_speed | 4.0 | 6.0 | 期望速度，m/s |
| road_speed_limit | 10.0 | 6.0 | 道路速度上限，m/s |
| lateral_accel_tight | 0.5 | 0.9 | 前方有曲率 >0.12/m 的路段，m/s² |
| lateral_accel_medium | 0.6 | 1.1 | 前方有曲率 >0.07/m 的路段，m/s² |
| lateral_accel_gentle | 0.7 | 1.3 | 其余路段，m/s² |

6 m/s 等于 21.6 km/h，是期望上限；实际速度仍由弯道、跟车、轨迹筛选及终点停车限制共同决定。前方背景车最高限速为 5 m/s，跟车时不会为了达到 6 m/s 而解除间距限制。当前统计平均曲率与 1.1 系数的实现保持不变，表中的横向加速度参数并非实际每一时刻的横向加速度硬上限。

## 运行

将 `onsite_speed_up_fix.zip` 传到 Ubuntu 的 `~/zw/text_map/`，在已有工程内覆盖：

```bash
cd ~/zw/text_map/sumo_carla_cosim && unzip -o ../onsite_speed_up_fix.zip
```

先用无背景车的第 1 个场景比较提速效果：

```bash
python run_python_onsite.py --curriculum scenarios/nanhu_curriculum/manifest.json --episodes 1 --config examples/python_onsite_speed_up.json --desired-speed 5 --gui --follow --realtime --output reports/course_fast_smoke/results.json
```

普通 XY 路线也可以使用：

```bash
python run_python_onsite.py --request examples/nanhu_route_carla.json --config examples/python_onsite_speed_up.json --gui --follow --realtime --draw-path
```

完成比较后，可将同一 `--config examples/python_onsite_speed_up.json` 加到 500 场景命令。想先尝试 5 m/s（18 km/h），额外添加 `--desired-speed 5`，它会覆盖配置文件中的期望速度。

## 判断仍然慢的原因

查看该场景 `episode_report.json` 的 `trace`，速度单位均为 m/s：

- `speed_limit` 已很低：曲率、跟车或终点限制正在起作用；空场和有交通场景对比可帮助区分。
- `target_speed` 很低：轨迹筛选后的目标速度偏低；检查 `reason`、`no_solution` 和候选数量。
- `target_speed` 明显高于 `speed`，且持续较久：再检查实际油门、刹车和车辆动力响应。
- `emergency=true`：先解决停车原因，提速参数不能解除紧急制动。

本机离线运动学验证与 CARLA 实际轮胎动力学不同；目标机先比较空场的横向误差、转向和碰撞结果，再运行带交通的课程场景。

本机 76 项测试通过，使用 6 m/s 提速配置对 10 类路线各回放一个空场场景，全部到达并停车。与相同场景的默认配置相比，环内平均速度由约 3.83–3.99 m/s 提高至 5.61–5.94 m/s；各回合最大绝对横向误差由约 0.22–0.26 米增至 0.46–0.58 米。因此目标机建议先加 `--desired-speed 5` 比较，确认稳定后再使用配置中的 6 m/s。比较结果见 `reports/curriculum_fast_offline/results.json`。
