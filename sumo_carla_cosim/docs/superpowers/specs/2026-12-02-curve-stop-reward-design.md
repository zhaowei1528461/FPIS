# Curve and goal-stop reward shaping

User approved adding reward feedback after removal of autonomous longitudinal rules. Keep RL terminal-speed planning and predictive overshoot allowed. Do not restore speed caps, AEB, predictive collision rejection, or change action/observation dimensions.

Add configurable defaults to RewardConfig: curve=1.0, curve_comfort_accel=1.2 m/s², stop_speed=2.0, stop_distance=15.0 m, goal_overshoot=100.0. Add RLEnvConfig.goal_overshoot_tolerance_m=3.0. These are initial experiment settings, not calibrated values.

Curve reward is `-curve*max(0,v²*abs(kappa)/curve_comfort_accel-1)²*dt`, evaluated on the actual post-action state. Stop gate is `g=(1-clamp(remaining/stop_distance,0,1))²`; stop reward is `-stop_speed*g*(abs(v)/max_target_speed)²*dt`. Multiply the existing positive speed term by `1-g`. Keep progress, goal, risk, action-change, time, offroad and collision terms. Do not pay a per-step positive reward for waiting or zero speed.

Actual forward overshoot beyond the endpoint's tangent by more than tolerance terminates with reason goal_overshoot and a once-only negative reward. Use endpoint-local signed distance, not clamped remaining or a global end-plane test that could fire elsewhere on a roundabout. Collision/offroad retain precedence; a collision finalized late supersedes goal_overshoot. A stopped goal retains its existing conditions. Overshoot failure does not imply collision, so do not add collision safety cost. No outcome may be triggered by a predicted trajectory alone.

Keep observation arrays and SCHEMA unchanged; add actual curvature, lateral-acceleration estimate, signed remaining, endpoint-local overshoot distance to metrics/info and include reward components in rollout telemetry. Validate positive normalization denominators and overshoot tolerance; zero reward weights disable their penalties. Document deployment and weighting limitations.

Approach chosen: a small pair of dense penalties plus explicit task failure; do not imitate a prescribed velocity profile or alter the policy's terminal-speed command. Execute inline in the supplied non-Git cosim folder as in the previous authorized task.
