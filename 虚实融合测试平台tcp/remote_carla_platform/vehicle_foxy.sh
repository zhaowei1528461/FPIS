#!/usr/bin/env bash
set -eo pipefail

action="${1:-}"
case "$action" in
    setup|agent|onsite) ;;
    *) echo "用法: bash vehicle_foxy.sh {setup|agent|onsite}" >&2; exit 2 ;;
esac

cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
ros_setup="${ROS_FOXY_SETUP:-/opt/ros/foxy/setup.bash}"
if [[ ! -r "$ros_setup" ]]; then
    echo "找不到 Foxy 环境 $ros_setup，请设置 ROS_FOXY_SETUP 指向 setup.bash。" >&2
    exit 1
fi
source "$ros_setup"

if [[ "${ROS_DISTRO:-}" != foxy ]]; then
    echo "请使用 ROS 2 Foxy 环境。" >&2
    exit 1
fi

runtime=.venv-foxy/bin/python
if [[ "$action" == setup ]]; then
    /usr/bin/python3 -c 'import sys; sys.exit(0 if sys.version_info[:2] == (3, 8) else "需要系统 Python 3.8")'
    if [[ ! -x "$runtime" ]]; then
        /usr/bin/python3 -m venv --system-site-packages .venv-foxy
    fi
    "$runtime" -m pip install --no-index --only-binary=:all: --find-links wheels -r requirements-foxy.txt
    "$runtime" -c 'import sys, rclpy, redis, pyproj; print("Python", sys.version.split()[0], "| Redis", redis.__version__, "| pyproj", pyproj.__version__)'
    exit 0
fi

if [[ ! -x "$runtime" ]]; then
    echo "请先从本目录执行 bash vehicle_foxy.sh setup。" >&2
    exit 1
fi
if [[ "$action" == agent ]]; then
    exec "$runtime" run_platform.py agent --config config.onsite.json
fi
exec "$runtime" onsite_bridge.py --config config.onsite.json
