# RL terminal speed implementation plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task.

**Goal:** Make Nanhu RL actions terminal speeds without autonomous longitudinal behavior, keeping trajectory feasibility and rewards.

**Architecture:** Add a bounded quartic primitive and an opt-in controller path, enabled by NanhuCosimEnv. Leave legacy controller operation intact.

**Tech Stack:** Python standard library, existing CARLA/SUMO adapters, unittest.

**Spec:** `docs/superpowers/specs/2026-12-02-rl-terminal-speed-design.md`

## Global constraints

- Reward function, reward settings, observation dimensions, and RL action mapping remain unchanged.
- Retain the prior mirror first-tick correction.
- Work in the supplied filesystem workspace; cosim is not a standalone Git checkout. Do not create commits in the unrelated Dreamer repository.

## Review focus

- Impossible acceleration/deceleration requests project toward the request and satisfy continuous polynomial extrema.
- Zero speed and near-zero jerk do not cause no-solution braking.
- Obstacles, high curvature, road speed settings, and destination proximity do not override the RL request.
- Plans crossing the route end remain valid; malformed tracking geometry fails explicitly.
- Actual collision/goal termination remains environment-owned; no reward or observation schema change.

## Task 1: terminal-speed trajectory and controller

Files: modify `python_onsite/trajectory.py`, `python_onsite/planner.py`, `python_onsite/models.py`; create `test/test_rl_terminal_speed.py`.

- [x] Write failing tests for exact terminal speed, analytical bounds, symmetric braking, no obstacle/curve/goal overrides, no calls to predictive collision logic, endpoint crossing, and unchanged legacy behavior.
- [x] Run the new tests and inspect expected failures.
- [x] Implement `bounded_quartic(s0,v0,vt,duration,max_acceleration,max_deceleration,max_jerk)` returning coefficients and feasible terminal speed. For zero boundary accelerations the bounds are `abs(delta_v)<=2*a*T/3` and `abs(delta_v)<=j*T*T/6`.
- [x] Implement `OnsiteController(..., terminal_speed_control=False)` with dedicated `_terminal_step`; no speed target sampling, obstacle prediction, collision rejection, or AEB. Add requested/planned terminal speed and constraint indicators to Decision.
- [x] Run targeted tests.

## Task 2: RL activation, reporting, validation, delivery

Files: modify `python_onsite/rl_env.py`, `python_onsite/telemetry.py`; extend regression tests and `RL_ENV.md`.

- [x] Test that the real env activates terminal mode and exposes requested/planned speed, while collision and goal outcomes remain unchanged.
- [x] Enable mode and add terminal speed reporting without changing existing observations/rewards.
- [x] Run complete `python -m unittest discover -s test -v` and Dreamer adapter tests.
- [x] Obtain independent read-only review, fix material findings with tests, and create/verify overlay zip.

## Execution ledger

- Scope and method: user explicitly requested modifying points 1 and 2 now with rewards untouched; execute inline without asking again about an already authorized change.
- Workspace: cosim has no .git; parent Git configuration fails at C:/Users/MEC. In-place reversible source edits and an overlay zip match existing delivery.
- Baseline: 129 cosim tests passed. Initial new tests failed because the terminal-speed API/mode did not exist; after implementation 11 passed and the full 140-test suite passed.
- Compatibility: 11 new tests passed under installed Python 3.8; production files also parse with Python 3.8 grammar.
- Reward/config SHA256 unchanged: rl_features.py AE34DED723C09650C03DD6E1C07806D6460986E5162227C2B259C51957E0B9FE; rl_config.py D36E9A4D1366B6EB73FD9E86532781FF7A9660BAAD577BA03C44180383814EC8.
- Adapter verification: default Python 3.14 lacks numpy; dsacenv lacks imageio. Base Anaconda Python 3.8 has the dependencies. Staging integration tests initially had four FileNotFoundError failures (configs.yaml rooted at integrations/dreamer); all seven installed adapter tests passed when run from the actual Dreamer tests directory. The other 11 timing/shared-eval/cleanup tests passed in the integration invocation.
- Review: independent reviewer found no Critical/Important issue. Two minor display issues (post-end sample stacking and fabricated legacy zero terminal values) reproduced with failing tests, then fixed; all 13 targeted tests passed. Final suites are rerunning for that telemetry change.
- Final results: 142 cosim tests passed in 45.736 seconds; 7 installed Dreamer adapter tests passed in 19.539 seconds after the final telemetry change. No live CARLA server or neural-network training was exercised. Overlay zip verified byte-for-byte against all 10 source files, excludes rewards/settings/scenes, and all bundled Python files parse as Python 3.8.
