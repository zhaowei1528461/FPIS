# 背景车辆销毁、映射和订阅检查

检查发现同步层没有排除已有映射的出生事件；重复事件可能覆盖映射并留下旧镜像。正常离场只依赖 SUMO arrived 事件，手动移除等情况可能漏检。close 在某辆车销毁失败时会跳过剩余车辆。

这份代码中，背景车辆状态通过 TraCI 直接读取，并未使用车辆订阅结果。原来的 `vehicle.subscribe` 是 SUMO 侧的多余通道；CARLA 的碰撞/IMU 监听挂在自车上，不是每辆背景车都有传感器。

修正：
- 移除同步层不使用的车辆订阅；保留实际使用的交通灯订阅。
- SUMO→CARLA、CARLA→SUMO 双向创建都排除已有映射和已销毁的 ID。
- SUMO 当前车辆集合与上一帧比较，补充识别手动删除；同帧出生又离场的车辆不创建镜像。
- 检查 CARLA actor 存活状态。源车消失时移除对应 SUMO 影子车；已删除 SUMO 车辆的重复 remove 仅忽略明确的 unknown-vehicle 错误，连接异常仍向上传递。
- 背景镜像意外消失时移除失效映射，并在同一回合中禁止继续 tick。CARLA tick 后的快照也会检查，避免缺车帧先进入训练。不会通过不断重新创建背景车来掩盖异常。
- 正常退出清空活动映射，尽力销毁所有所属资源后汇总错误，close 可重复调用。失败销毁的镜像仍保留给退出清理，避免过早丢失资源 ID。

碰撞或外观损坏不等于 actor 已销毁；仍存在的车辆继续作为障碍物。`mirrored_ids` 是原联仿报告使用的历史镜像 ID 集合，不是活动映射，正常离场后保留历史记录是预期行为。

此包包含上次地图复用与 worker 退出清理修正，保留 examples 配置、500 场景数据、日志和模型。将 `onsite_npc_lifecycle_fix.zip` 复制到 `~/ZW/dreamer_carla_sumo/`，停止训练后执行：

```bash
cd ~/ZW/dreamer_carla_sumo/sumo_carla_cosim
unzip -o ../onsite_npc_lifecycle_fix.zip
python install_dreamer_env.py --dreamer-root ../dreamer_huifang_10_21
```

上次更新尚未安装时，需要重启两个 CARLA 服务以清除旧残留；随后使用原训练命令。重复运行安装器是幂等的，不覆盖 actor/critic，也没有新增启动诊断打印。

验证：127 项联仿测试通过，包含 9 个新增生命周期回归测试：双向重复出生、同帧出生与离场、镜像消失并禁止重试、手动移除、源车消失、tick 中消失、首 tick 丢失镜像、部分清理失败。CARLA 生命周期事件由模拟对象注入；本机实际 SUMO 测试也通过，但没有实际 CARLA 服务器。目标机仍需观察连续多回合的 actor/传感器清理。这些发现不能单独证明就是前一次原生段错误的根因。
