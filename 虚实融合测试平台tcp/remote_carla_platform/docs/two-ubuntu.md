# 两台 Ubuntu 跨机联调

服务器是 `hmx@2080`，当前 Wi‑Fi IPv4 为 `10.83.1.229/15`。该地址来自 DHCP，每次联调前可用 `ip -br -4 addr` 复核。模拟车端是 `aaa@aaa-MS-7D48`，当前有线 IPv4 为 `192.168.2.10/24`。仿真机集中运行 Web、Redis 和 Worker，模拟车端运行 CSV Agent。

## 1. 先在车端 Ubuntu 验证到 2080 的 SSH

```bash
hostname
ip -br -4 addr
ip route get 10.83.1.229
ssh -o ConnectTimeout=5 hmx@10.83.1.229
```

出现 SSH 登录提示就可以继续。若显示拒绝连接，在 2080 本机执行 `sudo ss -ltnp 'sport = :22'` 检查连接是否有服务接收。未安装 SSH 服务时，用 `sudo apt install openssh-server` 安装，再用 `sudo systemctl start ssh` 启动。若已经监听但仍拒绝连接，核对 SSH 的监听地址、端口和入站访问规则。若超时，再检查两台设备之间的数据路径。如果确认双方无法通过所在网络直连，先使用实验室已有 VPN，或把两台设备接入授权的私有组网，再把下面的 `10.83.1.229` 替换为 2080 的 VPN 地址。[OpenSSH 手册](https://man.openbsd.org/ssh#-L) · [Tailscale 私有组网说明](https://tailscale.com/docs/how-to/quickstart)

## 2. 在 2080 上启动 Redis、后台和模拟 Worker

解压联调包并进入 `虚实融合测试平台tcp/remote_carla_platform`。已有的 Redis 实例可直接使用本机端口；若 Ubuntu 已装 Docker，可以通过本目录 Compose 启动一个绑定回环的测试实例。

```bash
docker compose up -d redis
```

2080 没有 Docker 时可安装 Ubuntu 的 `redis-server` 软件包，并运行 `sudo systemctl start redis-server`。使用系统 Redis 时，从本机执行 `redis-cli -h 127.0.0.1 ping`，并用 `ss -ltn 'sport = :6379'` 核对测试实例绑定回环地址。若 Redis 使用自定义端口或 ACL，则通过 `NANHU_REDIS_URL` 提供对应连接串。Redis 保持本机绑定，由 SSH 传输跨机流量。[Redis 网络安全文档](https://redis.io/docs/latest/operate/oss_and_stack/management/security/#network-security)

安装 Python 依赖后，在两个终端分别启动后台和 Worker。默认配置使用 `127.0.0.1:6379` 和 `127.0.0.1:8765`。

```bash
python -m pip install -r requirements.txt
python check_multihost.py redis
python run_platform.py backend
```

```bash
python run_platform.py worker --scene demo
```

## 3. 在另一台 Ubuntu 上启动 CSV Agent

车端的第一个终端保持隧道运行。下面同时转发 Redis 和网页，两个应用服务继续监听 2080 的本机回环地址。

```bash
ssh -NT -o ExitOnForwardFailure=yes -o ServerAliveInterval=15 \
  -L 127.0.0.1:16379:127.0.0.1:6379 \
  -L 127.0.0.1:18765:127.0.0.1:8765 \
  hmx@10.83.1.229
```

在车端解压同一份包。在第二个终端进入平台目录并运行：

```bash
python -m pip install 'redis>=5.2,<7'
export NANHU_REDIS_URL=redis://127.0.0.1:16379/0
python check_multihost.py redis
python run_platform.py agent --source csv --background-output run/background.json
```

## 4. 验收

在车端浏览器打开 `http://127.0.0.1:18765/`。可用任务页面手动发一辆背景车的任务，或在空闲时运行自动测试：

```bash
python check_multihost.py smoke --api http://127.0.0.1:18765 --count 1
```

自动测试检查两端主机名不同、自车和背景车序号推进、背景帧与自车帧有关联、停止已由双方确认。手动任务运行期间在车端执行 `cat run/background.json` 可以进一步确认 Agent 已收到了 2080 生成的车辆。测试断线时，在任务运行中中断车端的 SSH 隧道，在 2080 本机网页提交停止，再恢复同一条隧道。等待双方确认停止，车端背景快照清空。使用 `check_multihost.py redis` 比较两端与 Redis 的时钟差。配置默认定位有效期为 2 秒，时钟偏差应远小于这个值。

## 5. 连接实际 CARLA 与 SUMO

跨机通讯通过后，可先在 2080 上启动 CARLA 0.9.15，安装匹配的 Python API，把 `worker --scene demo` 替换为 `worker`，再用同一份 CSV 检查位置、航向、背景车和停止清理。此模式由平台 Worker 负责 CARLA Tick，并由 CARLA Traffic Manager 生成背景车。

若 2080 要使用 SUMO 生成背景交通，按 [2080 的 CARLA–SUMO 接入说明](cosim-2080.md) 改用 `worker --scene cosim`。
