# Map CTRA Risk Implementation Plan

> **For agentic workers:** Use superpowers:executing-plans to implement the approved design inline, with test-driven-development and a final independent review.

**Goal:** Feed the existing trajectory risk evaluator with time-aligned ego plans and map-constrained CTRA NPC predictions.

**Architecture:** Read authoritative NPC kinematics, predict on connected OpenDRIVE lanes, combine the chosen ego spatial path with its longitudinal timing, and compute the risk before each simulation tick. Apply actual collision/offroad overrides after the tick through the existing cost channel.

**Tech Stack:** Python 3.8+, standard library, existing NumPy; CARLA/TraCI only at the scene-reading boundary.

**Spec:** `docs/superpowers/specs/2026-12-03-map-ctra-risk-design.md` (user approved 2026-12-03).

## Global Constraints

- Preserve all current RewardConfig defaults and example JSON bytes.
- Preserve controller actions, physical limits, steering filtering, fallback and terminal semantics.
- Predict from one source frame, 1.5 s horizon and 0.1 s sampling by default; no future SUMO routes.
- Use all perceived NPCs; preserve risk formula and continuous weight/clip mapping.
- Work in the existing user workspace; retain scoped before snapshots rather than modify the unrelated dirty Dreamer repository or commit user changes.

## Review Focus

- Duplicate frame sampling must preserve a valid yaw-rate estimate and remove stale history.
- Lane matching must retain lateral offset without teleporting to adjacent/opposite lanes.
- Failed map continuation must produce continuous CTRA fallback, not omit the actor.
- Ego fallback path and terminal extrapolation must share the plan's actual timing.
- Risk diagnostics, action-repeat cost and real terminal overrides must refer to the correct source frame.

## Task 1: Scene kinematics

Files: `python_onsite/carla_scene.py`, `simulation_session.py`, `models.py`; new `test/test_risk_kinematics.py`.

Interfaces: `NpcKinematics.update(id, yaw, time, speed, acceleration)` supplies wrap-safe current yaw-rate; `read_scene(..., kinematics=None, sim_time=None)` preserves existing callers. Ego has optional local geometry-center offsets used only by risk conversion.

- [x] Write and run failing history / mirror and native scene-reading tests.
- [x] Implement measured acceleration, timestamped yaw history, lifecycle clearing and risk-only geometry offset fields.
- [x] Run kinematics and existing session/scene tests; record results.

## Task 2: Time-aligned trajectory prediction

Files: new `python_onsite/risk_prediction.py`, `risk_cost.py`, `trajectory_risk.py`; modify `rl_config.py` only to add `RiskConfig`; new `test/test_trajectory_risk.py`.

Interfaces: `predict_obstacle(obstacle, map_data, times, settings)` returns the legacy trajectory fields plus map diagnostics; `ego_prediction(controller, decision, ego, times)` returns a legacy trajectory and path-source diagnostics; `TrajectoryRisk.compute(controller, decision, frame)` returns raw/weighted risk and source-frame diagnostics. All internal predictors use right-handed SI units and future-only equal times.

- [x] Write failing CTRA, stopping, map-topology, branch-choice, continuity, ego timing, reused-path, endpoint and control-hold tests.
- [x] Add validated standalone RiskConfig and connected-lane prediction with documented tuning.
- [x] Port the original risk evaluator; use the exact chi-square df=2 survival identity exp(-distance_squared/2) to avoid a new SciPy runtime dependency, verifying against the original implementation.
- [x] Implement ego time conversion, actual path selection, bbox offset transformation and bounded hold-control prediction.
- [x] Verify crossings at equal/different arrival times, no NPC zero risk, nonfinite attribution and legacy evaluator equivalence.

## Task 3: Environment cost integration and delivery

Files: `rl_env.py`, `rl_features.py`; new `test/test_risk_env.py`, `docs/trajectory_risk.md`.

Interfaces: `reward_and_cost(..., predicted_risk=0.)` uses the supplied weighted trajectory risk and existing terminal overrides; `info.trajectory_risk` contains the last source-frame diagnostics and action-repeat aggregates.

- [x] Write failing frame-alignment, action-repeat, all-neighbor, actual-terminal and reward/control-invariance tests.
- [x] Compute risk immediately after the plan, before advancing, then send it into cost after actual outcomes.
- [x] Add reset-safe finite diagnostics to info and telemetry without altering observation dimensions.
- [x] Run the complete cosim suite and actual Dreamer adapter tests, validate preserved reward defaults / configuration and controller files.
- [x] Request independent review, fix important findings with regressions, document exact checks and package only the scoped files.

## Ledger

User approved the supplied design and requested implementation. No further design or execution confirmation is required. Risk work resumes; the separate NaN patch-transfer issue is not changed by this work.

Task 1: complete — three new measurement tests and seven existing session tests passed.

Task 2: complete — nineteen prediction/configuration tests passed, including all 63 real map lanes at two start positions. Original evaluator comparison passed separately under the existing Python 3.11/SciPy environment.

Task 3: integration implemented; five new environment tests passed. First complete suite: 216 checks, one optional SciPy comparison skipped in Python 3.8 but separately passed in Python 3.11; seven actual Dreamer adapter tests passed. Final post-review suite and scoped delivery pending.

Ruling: Use the exact chi-square df=2 survival identity — preserves the risk model without adding SciPy to the independent simulator — only sub-ulp tail subtraction differences.

Ruling: Clean only prediction-private XODR geometry at <=0.35 m reversal spikes, and resample at <=0.5 m — real map probes exposed false velocity peaks from digitization — original map/controller remain byte-identical.

Ruling: Parameterize lateral relaxation by travelled distance — map-corrected CTRA must stop lateral movement when braking reaches zero — constant-speed behavior keeps the documented time scale.

Ruling: At a reference endpoint a legitimate empty control path uses endpoint-tangent risk extrapolation — avoids turning a normal endpoint transition into a runtime error — does not change controls or goal logic.

Review findings fixed with red/green tests: map-braking drift, stopped ego bbox heading, endpoint empty path, tiny negative acceleration requesting an astronomically distant stop-time derivative.

Task 3: complete ? final cosim suite 222 checks (221 passed here, original SciPy equivalence check separately passed), actual Dreamer adapter suite 8 passed. Final independent review: all reported Important findings resolved; no outstanding Critical/Important. Python 3.8 compilation passed for all nine runtime files.

Delivery: onsite_map_ctra_risk_fix.zip, scoped runtime files, four test modules, design/plan/usage docs and a hash manifest. No changes to Dreamer algorithms, checkpoints or replay files.
