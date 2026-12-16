# Speed-scaled goal reward

User requested nonzero proportional goal reward at speeds above the former hard arrival-speed threshold. Interpreted formula, communicated to user: `reward.goal / max(1, abs(actual_vx_mps))`. Speeds <=1m/s receive full configured goal; 6m/s receives 1/6. Remove the .2m/s eligibility gate while retaining existing goal-position criteria and collision/offroad/overshoot precedence. A reached goal is still a once-only terminal outcome. Preserve all configured weights and previously completed steering/fallback/NPC changes.

- [x] RED: reward scaling/cap, measured speed, timestep independence, moving arrival/action_repeat, collision precedence.
- [x] GREEN: change reward formula and position-only goal eligibility.
- [x] Update stale stopping criteria in docs; regression tests, real adapter/process verification, independent review.
- [x] Deliver verified cumulative ZIP excluding user reward config/example JSON, document changed goal semantics.

Use executing-plans inline; apply existing debugging, TDD, and verification workflows. Production edits limited to rl_env.py and rl_features.py. No CARLA testing available here.

Verified: full193 cosim tests and8 installed adapter/process tests passed underPython3.8. Independent review found no important issue. Cumulative22-file ZIP matches source byte-for-byte, excludes user config and examples; user reward config SHA unchanged.
