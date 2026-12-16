# 网页显示每帧策略推理耗时

将 `onsite_inference_timing_fix.zip` 复制到 `~/ZW/dreamer_carla_sumo/`。
停止 Python 训练后执行：

```bash
cd ~/ZW/dreamer_carla_sumo/sumo_carla_cosim
unzip -o ../onsite_inference_timing_fix.zip
python install_dreamer_env.py --dreamer-root ../dreamer_huifang_10_21
```

如果实际训练目录是 `dreamer_10`，将安装目标改为该目录。此次需要重新运行安装器，把计时包装接到 Dreamer 的策略调用；安装前自动备份，重复执行不会重复插入。随后重新运行原训练命令，浏览器 Ctrl+F5 刷新。两个 CARLA 服务继续使用 2000、2010。

南湖配置默认 `run.policy_timing=True`。网页右侧显示：
- 本帧策略调用完成耗时，单位 ms。
- 输入观测的仿真帧号，训练或评估阶段。
- 环境批次大小：双环境训练为 2，借用单环境评估为 1。
- 最近 30 秒曲线；当前值每次推理更新，曲线最高 20 Hz、有界 600 点。

时间涵盖完整 `agent.policy`，包括输入处理、状态估计、网络前向、采样与设备结果同步；不包含训练更新、联仿 tick、规控和显示传输。合批延迟不按环境数平分。首调用可能包含编译初始化，不会截掉较大的真实测量值。随机预填阶段显示等待数据。

输入帧号由环境在同一同步观测上补全，过期帧和过期回合的数据不会写入当前显示。终止帧上不执行的动作推理不发布；最后一条有效动作的计时可保留在终止画面。新回合清空曲线。

计时不进入策略观测、动作空间或训练损失。使用 `--run.policy_timing False` 可以关闭计时及其显示传输。

验证：115 项联仿测试、15 项 Dreamer 接口/计时测试通过；包含异步计算等待、排除发布耗时、真实双进程传输、训练/评估切换、帧对齐与清理、安装器升级和重复安装。真实 Chrome 已核对界面。预览 `reports/policy_inference_dashboard.png` 使用离线 NumPy 测试策略，数值不是 Dreamer/GPU 性能；目标机 GPU 推理仍需运行验证。
