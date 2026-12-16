# 两个联仿环境，复用其中一个评估

将 `onsite_two_env_eval_fix.zip` 复制到测试机 `~/zw/text_map/`，在现有联仿目录解压并安装：

```bash
cd ~/zw/text_map/sumo_carla_cosim
unzip -o ../onsite_two_env_eval_fix.zip
python install_dreamer_env.py --dreamer-root ../dreamer_huifang_10_21
```

如果实际训练目录是 `dreamer_10`，把 `--dreamer-root` 指向该目录。安装器会备份并合并训练入口、评估驱动、配置和适配器，不覆盖 actor/critic。无法识别现有代码时会在写入前报错。

只启动两个 CARLA 服务：分别在两个终端进入 CARLA 目录并执行对应命令。

```bash
./CarlaUE4.sh -RenderOffScreen -nosound -quality-level=Low -carla-rpc-port=2000
./CarlaUE4.sh -RenderOffScreen -nosound -quality-level=Low -carla-rpc-port=2010
```

进入实际 Dreamer 目录启动训练：

```bash
python train.py --configs osrp_sumo_lag_vector nanhu_cosim --method nanhu_cosim --logdir ./nanhu_dreamer_log/ --envs.amount 2 --envs.parallel process --run.eval_reuse_train True
```

- 门控启用后，worker 0 由主策略采样，worker 1 由对偶策略采样。
- 到评估时机后，先让 worker 0 完成本回合，再暂停训练 batch。
- worker 0 单独执行主策略评估；评估回放与训练回放分开，不更新网络。
- 评估结束后 worker 0 重置开始训练，worker 1 从暂停处继续。
- 评估使用独立课程游标和随机状态，日志在 `train_worker_0/evaluation/`。
- 网页仍使用 `http://127.0.0.1:8765/`。不需要 3000/3010 CARLA 服务。

验证：108 项联仿测试及 11 项 Embodied 接口/切换测试通过，包含真实双进程自行车交互。目标机 CARLA 和神经网络训练尚需实测。完整说明见 `RL_ENV.md`。
