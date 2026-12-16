# Curve and stop rewards implementation plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task.

**Goal:** Add curvature and terminal-stop learning signals without planner intervention.

**Architecture:** Extend existing post-action metrics, reward config and reward function; add actual overshoot outcome to the environment. Keep all controller behavior unchanged.

**Tech Stack:** Python standard library, unittest, existing Dreamer adapter.

**Spec:** `docs/superpowers/specs/2026-12-02-curve-stop-reward-design.md`

## Global constraints

- Keep action/observation dimensions and terminal-speed trajectory mode.
- Do not add rule caps, AEB or predicted collision/endpoint rejection.
- Initial reward weights must be documented as uncalibrated.

## Review focus

- Forward endpoint overshoot, reversed routes, and nearby endpoint geometry earlier in route.
- Stop/curve terms use actual speed; requesting high speed while stopped does not earn a fake penalty or reward.
- Zero penalty weights, positive normalizers, NaN/invalid tolerances.
- Repeated zero-speed steps cannot farm positive stopping reward; terminal outcome paid once.
- Collision precedence and sensor finalization with action_repeat preserved.

## Task 1: reward and metrics

Files: `python_onsite/rl_features.py`, `python_onsite/rl_config.py`, new `test/test_rl_reward_shaping.py`.

- [x] Write failing tests for curve threshold/sign/speed, dt scaling, stop gate/fade, stationary behavior, config validation and signed endpoint metrics.
- [x] Run RED; implement exact formulas and metrics in spec; run GREEN.

## Task 2: outcome and reporting

Files: `python_onsite/rl_env.py`, reward tests, `RL_ENV.md`, new `RL_REWARD_SHAPING.md`.

- [x] Test actual overshoot failure, no failure from predicted overshoot, terminal once, stopped goal and collision precedence.
- [x] Add outcome, info and reward components in snapshots, without modifying controller.
- [x] Run full cosim and installed adapter suites; independent review; create and verify cumulative overlay zip excluding user's example settings/scenes.

## Ledger

- User said 可以修改 in response to the specific reward proposal; execution is authorized without another approval round.
- Existing 142-test cosim / 7-test installed adapter baseline from the immediately preceding change. Source inspected matches that state. Work in-place; no separate Git repo for cosim.
- Initial RED: new reward fields/metrics absent and actual overshoot not terminal. After implementation 14 tests passed on Python 3.14 and Python 3.8; full 156 tests + 7 adapter tests passed.
- Added action_repeat and stricter tolerance cases. The stricter-tolerance test failed (stopped vehicle beyond configured tolerance incorrectly received goal); moved actual overshoot before goal, preserving collision/offroad precedence. All 16 targeted tests passed.
- Final verification: 158 cosim tests passed (61.127 s), 7 installed adapter tests passed (24.359 s). Independent reviewer ran all 16 new tests and found no Critical/Important issue. Optional offroad+overshoot dedicated regression deferred; code retains explicit offroad precedence.
- Packaging: verified cumulative 14-file zip, source bytes match, all Python files parse as Python 3.8. Planner/trajectory/models/telemetry/CARLA mirror code matches the previously shipped terminal-speed patch. User JSON/scenes/models excluded. Real CARLA and neural training not tested.
