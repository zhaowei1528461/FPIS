"""Nanhu model worker. Only the selected training stack is imported."""
import importlib
import json
import os
from pathlib import Path
import sys

import numpy as np


def load_sb3(settings):
    from train_nanhu_sb3 import load_algorithm
    from nanhu_sb3_lag import dsact_lag_class, ppo_lag_class

    ppo = settings["algo"] == "ppo"
    base = load_algorithm("ppo" if ppo else "dsact", Path(settings["upstream"]))
    algorithm = ppo_lag_class(base) if ppo else dsact_lag_class(base)
    # DSAC normally allocates a million-transition training buffer at load time.
    options = {} if ppo else {"buffer_size": 2}
    model = algorithm.load(settings["checkpoint"], device=settings["device"], **options)
    if model.observation_space.shape != (63,) or model.action_space.shape != (1,):
        raise ValueError("Expected a Nanhu policy with 63 inputs and one speed action")

    def predict(obs, first):
        vector = np.concatenate((obs["state"], obs["route"])).astype(np.float32)
        action, _ = model.predict(vector, deterministic=True)
        return action

    return predict


def load_dreamer(settings):
    import embodied
    from ruamel.yaml import YAML

    root = Path(settings["training_root"])
    agent_module = importlib.import_module(root.name + ".agent")
    saved = YAML(typ="safe").load(Path(settings["config"]).read_text(encoding="utf-8"))
    if saved["task"] != "cosim_nanhu":
        raise ValueError("Expected a cosim_nanhu Dreamer config")
    config = embodied.Config(saved).update({
        "jax.platform": settings["device"], "jax.policy_devices": [0], "jax.train_devices": [0],
        "jax.prealloc": False,
    })
    # Only the observation spaces are needed. Do not start another CARLA/SUMO session.
    spaces = dict(state=embodied.Space(np.float32, (31,)), route=embodied.Space(np.float32, (32,)),
                  reward=embodied.Space(np.float32), cost=embodied.Space(np.float32),
                  is_first=embodied.Space(bool), is_last=embodied.Space(bool),
                  is_terminal=embodied.Space(bool), arrive_dest=embodied.Space(bool))
    actions = dict(action=embodied.Space(np.float32, (1,), -1., 1.), reset=embodied.Space(bool))
    agent = agent_module.Agent(spaces, actions, embodied.Counter(), config)
    checkpoint = embodied.Checkpoint()
    checkpoint.agent = agent
    checkpoint.load(settings["checkpoint"], keys=["agent"])
    carry = None

    def predict(obs, first):
        nonlocal carry
        batch = {key: np.zeros((1,) + space.shape, space.dtype) for key, space in spaces.items()}
        batch["state"][0] = obs["state"]
        batch["route"][0] = obs["route"]
        batch["is_first"][0] = first
        outputs, carry = agent.policy(batch, None if first else carry, mode="eval")
        return outputs["action"][0]

    return predict


def main():
    # Keep framework diagnostics (including native stdout writes) off the reply pipe.
    replies = os.fdopen(os.dup(sys.stdout.fileno()), "w", encoding="utf-8")
    os.dup2(sys.stderr.fileno(), sys.stdout.fileno())
    settings = json.loads(sys.stdin.readline())
    root = Path(settings["training_root"])
    sys.path[:0] = [str(root), str(root.parent)]
    predict = load_dreamer(settings) if settings["algo"] == "dreamer" else load_sb3(settings)

    def respond(obs, first):
        action = np.asarray(predict(obs, first))
        if action.shape != (1,) or not -1 <= action[0] <= 1:
            raise ValueError(f"Invalid speed action {action!r}")
        print(json.dumps(float(action[0]), allow_nan=False), file=replies, flush=True)

    # Complete first-frame and recurrent JIT compilation before ROS starts its timer.
    sample = dict(state=[0.] * 31, route=[0.] * 32)
    predict(sample, True)
    respond(sample, False)
    for line in sys.stdin:
        request = json.loads(line)
        respond(request["obs"], request["first"])


if __name__ == "__main__":
    main()
