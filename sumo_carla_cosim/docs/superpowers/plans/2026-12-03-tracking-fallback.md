# Tracking fallback and normal episode completion

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task.

**Goal:** Stabilize RL steering commands and handle expected lateral tracking infeasibility as a normal done after short validated reuse of the last valid lateral path.

**Architecture:** Typed TrackingError for corridor/singular geometry; commit spatial cache only after validation. Separate spatial path construction from current-state tracking control. Reuse cached spatial coefficients by current station, bounded by remaining valid length, deviation/heading and a consecutive fallback timer. Keep latest policy longitudinal terminal speed. Add a slew bound after existing steering filter for RL mode.

**Tech Stack:** Python standard library, existing CARLA/SUMO adapter, unittest.

**Spec:** User confirmed -25 degrees was the web steering command, expected geometry failure should produce done instead of crashing, and selected short reuse before done. Defaults: steer_rate_low_speed_deg_s=60 at <=2m/s, steer_rate_high_speed_deg_s=20 at >=6m/s, linearly interpolated, tracking_fallback_seconds=0.3, tracking_fallback_max_error_m=0.5; initial configurable values, not vehicle-calibrated limits. Keep all user reward weights, no AEB/obstacle-collision filter or longitudinal rule caps.

## Global constraints

- Only explicit expected tracking geometry errors recover; unexpected ValueError/transport errors propagate.
- Never commit failed candidate geometry, extrapolate a cached polynomial past its saved domain, or reuse the previous steering command as a substitute for retracking a valid path.
- On exhausted/invalid fallback, hold the last bounded steering command for the normal final physical tick while applying the current longitudinal policy command; no replacement braking or extra simulator ticks. Return real post-action state as tracking_failure, truncated=True, terminated=False unless an actual collision/offroad/goal outcome takes precedence. This is controller-caused episode truncation; reuse existing timeout penalty and keep collision cost based on actual outcomes.
- Actual terminal outcomes and sensor callback finalization retain priority. Worker/adapter sees is_last and resets normally.
- Normal observations/action shapes unchanged. Log raw/smoothed/applied steering, fallback status/age and geometry failure context.
- Do not bundle or overwrite user-edited rl_config.py, example JSON, scenes/models; ego-spawn changes previously reverted must remain reverted.

## Review focus

- Max angular increment respects dt, including direction reversal and first command.
- Failed new candidate cannot contaminate cache; fallback realigns using current station and current state.
- Deadline, cached-domain exhaustion, deviation, heading and fallback validity.
- Every action_repeat substep includes a real tick; tracking truncation occurs once and never crashes remote worker.
- No accidental swallowing of unrelated errors or changed reward weights.

## Tasks

- [x] RED/GREEN: slew limiter and config validation tests; implement optional rate after existing moving average.
- [x] RED/GREEN: typed geometry errors, delayed cache commit, bounded reuse, and failure-decision tests; refactor tracker/control, add telemetry fields.
- [x] RED/GREEN: environment truncation/reward/finalization and process adapter reset tests; update prior contract test to distinguish typed geometry and unexpected errors.
- [x] Run complete cosim suite and installed adapter tests, independent review, verified cumulative zip preserving user config.

## Ledger

- Source inspected: current spatial_profile was written before corridor validation; old profile domain length was not retained. Current filter is a 0.3s weighted mean with no rate bound. User selected fallback then done explicitly.
- Execute inline in non-Git cosim workspace. User reward defaults differ from old archive and must be preserved byte-for-byte.

- User steering-rate correction applied: rate depends on measured |vx|, with configurable 2/6m/s breakpoints and 60/20deg/s limits; legacy non-RL weighted filter preserved.
- New geometry regression reproduced the original corridor exception before implementation. Focused 17 tracking tests pass on Python3.8; original full 187-test suite and 7 adapter tests passed; new real process protocol reset test passed. Final Python3.8 full suite and independent review pending.

- Final verification: Python3.8 full cosim189 tests pass (72.111s); installed adapter7 + dedicated real process fallback/reset1 pass. Independent read-only review found no critical/important issues. Cumulative22-file archive verified byte-for-byte against source, excludes user reward config and all example/scenario files. Reward config and original NPC/ego session source hashes preserved. CARLA server calibration remains target-machine work.
