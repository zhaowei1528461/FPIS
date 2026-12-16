# RL terminal speed control

Approved scope: the user's 2026-12-02 instructions require RL speed as the longitudinal trajectory's terminal speed, acceleration/deceleration/jerk feasibility retained, removal of rule speed caps, automatic destination stopping, AEB, and predictive collision rejection. Rewards and observation dimensions stay unchanged.

Enable a dedicated terminal-speed mode only for NanhuCosimEnv. Keep standalone OnsiteController's existing mode for non-RL tools. In RL mode generate one longitudinal quartic at the policy's terminal speed. If infeasible within the configured horizon, project to the closest reachable terminal speed using analytical acceleration and jerk bounds, without substituting another efficiency-selected speed or full braking. Preserve the existing quartic's zero initial/terminal acceleration convention. These are trajectory constraints, not guarantees on CARLA's measured acceleration or cross-frame jerk.

Do not evaluate curvature, following-distance, road-speed, or destination speed caps in this mode. Do not predict obstacles, reject collision trajectories, or score obstacle avoidance. Track the reference centerline; geometry failures raise an episode error instead of issuing AEB. Keep actual collision and stopped-at-goal detection in the environment unchanged. Allow longitudinal plans to extend past route length so overshooting a goal cannot trigger an automatic stop through trajectory rejection. Near route end, tracking may finish without forcing braking.

Expose requested and feasible terminal speeds and physical projection in info/telemetry; retain existing controller target speed semantics (the trajectory's 4-second sample, clamped to its horizon). Do not relabel these as actual vehicle speed.

Approaches considered: keeping RL as a cap was rejected by the user; rewriting all standalone controllers would unnecessarily change non-RL operation. A dedicated RL mode provides the requested semantics while preserving those tools.

Delivery: regression tests, full cosim suite, read-only independent review, and a small Linux overlay zip. Existing first-tick mirror fix must remain present. No reward tuning, AEB fallback, artificial goal stopping, model architecture changes, or checkpoint migration.
