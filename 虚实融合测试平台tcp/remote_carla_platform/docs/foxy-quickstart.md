# 南湖虚实融合车端 · Foxy 完整包

在 Ubuntu 20.04 的新车端解压。包内含 Agent、ROS2 规控桥、南湖 OpenDRIVE 地图、全局规划器、Python Onsite 规控和制动查表，以及适合 x86_64 和 ARM64 的 Python 3.8 离线依赖。系统需已安装 ROS 2 Foxy、OpenSSH 客户端和 Python 3.8 的 `venv`。车辆原有定位和底盘节点由原车端工程启动。

## 配置和安装

从解压目录进入平台目录。

```bash
cd "虚实融合测试平台tcp/remote_carla_platform"
```

编辑 `config.onsite.json`。远程主机改 `ssh.host` 和 `ssh.user`，Web 地址改 `agent.web_url`，Redis 键前缀、频道和车辆 ID 与云端一致。沿用已经建立的 SSH 隧道时，将 `ssh` 设为 `null`。自车定位读取配置的 `agent.ros_topic`，默认 `/global_info`。

```bash
bash vehicle_foxy.sh setup
```

首次启动自动 SSH 转发前，用相同地址登录一次，确认 SSH 主机指纹。自定义 Foxy 安装路径可以通过 `ROS_FOXY_SETUP` 指定，两个终端沿用车辆原工程的 `ROS_DOMAIN_ID`。

## 启动

在两个终端进入同一个平台目录，分别执行下面两条命令。

```bash
bash vehicle_foxy.sh agent
```

```bash
bash vehicle_foxy.sh onsite
```

打开 `agent.web_url`，用一辆背景车的新任务验收。依次查看 `/global_info`、`/global_plan`、`/obs_info` 和 `/onsite/ctrl_preview`。默认通过预览话题核对控制输出。

[详细接入与台架验收说明](虚实融合测试平台tcp/remote_carla_platform/docs/onsite-ros2-integration.md)
