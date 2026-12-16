# NPC staging collision fix implementation plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task.

**Goal:** Remove temporary staging occupancy collisions and preserve actionable failure details.

**Architecture:** Spawn at elevated coordinates; synchronously disable physics and place each actor at its SUMO pose before the next birth. Only explicit collision errors receive two bounded alternate-height attempts, without simulator ticks. Keep genuine missing-mirror errors fatal.

**Tech Stack:** CARLA 0.9.15 commands, Python/unittest.

**Spec:** User log confirms spawn-position collision but not the identity of the colliding actor. Reproduce staging overlap, fix that mechanism, and retain diagnostics for residual causes. CARLA server ignores do_after command errors, so configuration/placement use checked batch responses.

## Global constraints

- No policy/reward/traffic-input changes, dropped NPCs, extra simulator ticks, or blanket error suppression.
- Staging offsets are 25/50/75 m relative to intended pose; final road pose is unchanged.
- Placement failures roll back created actors by ID, without stale is_alive checks.

## Review focus

- Staging overlap, all heights blocked, non-collision failures.
- Physics/placement and rollback failures, transport errors.
- Initialization failure must be detected before reset returns an observation.
- Error includes SUMO ID/type, blueprint, pose, stage, original failure.

## Tasks

- [x] Write failing no-tick spawn occupancy/retry/rollback tests in test/test_carla_spawn.py; implement in cosim/carla_simulation.py; run GREEN.
- [x] Write failing context tests in lifecycle/session suites; preserve details in cosim/synchronization.py and reject incomplete resets in python_onsite/simulation_session.py.
- [x] Run cosim and installed adapter suites; independent review; verify cumulative zip excluding user settings/scenes/models.

## Ledger

- Authorized bugfix; execute inline in existing non-Git cosim folder. Previous baseline 158 cosim and 7 adapter tests passed.
- Direct runtime cause is confirmed collision; staging overlap is a reproducible candidate mechanism, not proof of the colliding actor in the user's run.
- RED→GREEN: original adapter reproduced collision for overlapping staging boxes, ignored configuration error, failed bounded collision retry and skipped cleanup before first snapshot. Added direct RPC configuration/placement and checked rollback; lifecycle/session context tests then passed.
- Review found failed-rollback ownership loss and missing episode context on raised RPC errors. Added failing tests for both, retained pending cleanup IDs until successful placement/rollback, retried pending IDs in close, and enriched reset/advance errors with explicit chaining. Reviewer follow-up confirmed both resolved, no further material findings.
- Final verification: 172 cosim tests passed in 66.214 seconds; 7 installed Dreamer adapter tests passed in 23.542 seconds; 10 spawn tests also passed under actual Python 3.8. Bundled Python grammar checked as 3.8. No actual CARLA server run performed.
- Delivery: 19-file cumulative overlay zip, byte-matched against source, no examples JSON/scenes/models. Reward/config/RL env/planner/trajectory bytes unchanged relative to the preceding reward patch.
