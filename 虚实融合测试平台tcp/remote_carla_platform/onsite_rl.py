"""Select one Nanhu speed policy for the ROS2 Onsite bridge."""
import argparse
from concurrent.futures import ThreadPoolExecutor, TimeoutError
from contextlib import contextmanager
import json
import os
from pathlib import Path
import subprocess
import sys

from onsite_bridge import run_bridge
from platform_core import number


def arguments(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path(__file__).with_name("config.onsite.json"))
    parser.add_argument("--models", type=Path, default=Path(__file__).with_name("config.rl.json"))
    choice = parser.add_mutually_exclusive_group(required=True)
    for algo in ("ppo", "dreamer", "dsac"):
        choice.add_argument("-" + algo, "--" + algo, dest="algo", action="store_const", const=algo)
    choice.add_argument("--algo", choices=("ppo", "dreamer", "dsac"))
    parser.add_argument("--check", action="store_true", help="Load and run a sample without ROS2")
    return parser, parser.parse_args(argv)


def model_settings(path, algo):
    path = path.resolve()
    config = json.loads(path.read_text(encoding="utf-8-sig"))
    settings = dict(config[algo], algo=algo, training_root=config["training_root"])
    settings["max_target_speed"] = number(config["max_target_speed"], "max_target_speed", .001)
    settings["timeout"] = number(config["inference_timeout_ms"], "inference_timeout_ms", 1) / 1000
    for key in ("training_root", "checkpoint", "config" if algo == "dreamer" else "upstream"):
        value = Path(os.path.expandvars(settings[key])).expanduser()
        target = (path.parent / value).resolve()
        if key in ("config", "checkpoint"):
            if not target.is_file():
                raise FileNotFoundError(f"{algo}.{key} 文件不存在 {target}，请检查 {path}")
        elif not target.is_dir():
            raise NotADirectoryError(f"{key} 目录不存在 {target}")
        settings[key] = str(target)
    python = settings.get("python")
    if python:
        executable = Path(os.path.expandvars(python)).expanduser()
        settings["python"] = str((path.parent / executable).resolve())
    else:
        settings["python"] = sys.executable
    return settings


class SpeedPolicy:
    def __init__(self, predict, max_speed):
        self.predict = predict
        self.max_speed = max_speed
        self.reset()

    def reset(self):
        self.previous_action = 0.0
        self.near = None

    def target_speed(self, ego, traffic, reference):
        from python_onsite.rl_features import encode_observation

        obs, metrics = encode_observation(ego, traffic, reference, self.previous_action, self.near)
        action = number(self.predict(obs, self.near is None), "RL action", -1, 1)
        self.previous_action = action
        self.near = metrics["index"]
        return (action + 1) * .5 * self.max_speed


@contextmanager
def inference(settings):
    # Separate interpreters keep ROS2, JAX and the two incompatible SB3 checkouts isolated.
    worker = Path(__file__).resolve().with_name("rl_policy.py")
    command = [settings["python"], "-X", "utf8", "-u", str(worker)]
    # Embodied resolves configs.yaml relative to the working directory on Windows.
    process = subprocess.Popen(command, cwd=settings["training_root"], stdin=subprocess.PIPE,
                               stdout=subprocess.PIPE, text=True, encoding="utf-8")
    with ThreadPoolExecutor(max_workers=1) as reader:
        def exchange(request, timeout):
            if process.poll() is not None:
                raise ValueError("强化学习推理进程已退出，请重启入口")
            process.stdin.write(json.dumps(request, allow_nan=False) + "\n")
            process.stdin.flush()
            try:
                response = reader.submit(process.stdout.readline).result(timeout=timeout)
            except TimeoutError:
                # Never consume a late action as the answer for a newer frame.
                process.kill()
                process.wait()
                raise ValueError(f"强化学习推理超时，已停止模型进程 ({timeout:g} s)") from None
            if not response:
                raise ValueError("强化学习推理进程中断，请检查模型与 Python 环境")
            return json.loads(response)

        def predict(obs, first):
            return exchange(dict(obs=obs, first=first), settings["timeout"])

        try:
            sample = number(exchange(settings, 300), "warmup action", -1, 1)
            print(f"模型已加载 | {settings['algo']} | {settings['checkpoint']} | 预热动作={sample:.5f}")
            yield SpeedPolicy(predict, settings["max_target_speed"])
        finally:
            if process.poll() is None:
                process.terminate()
            process.wait()
            process.stdin.close()
            process.stdout.close()


def main(argv=None):
    parser, args = arguments(argv)
    try:
        settings = model_settings(args.models, args.algo)
        with inference(settings) as policy:
            if not args.check:
                run_bridge(args.config, parser, policy)
    except (ValueError, KeyError, OSError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
