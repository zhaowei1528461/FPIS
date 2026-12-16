# Actor backward failure capture and replay

> **For agentic workers:** Use superpowers:executing-plans inline and one independent review before delivery.

**Goal:** Capture the exact failed training inputs before host state is overwritten, and replay that update under JAX NaN/Inf debugging without changing the training objective or hiding invalid gradients.

**Evidence:** User's new FP32 update5918 has nonfinite main actor gradients, first reported leaf actor/dist_out/out/bias; loss and old model/Adam state were finite. Latest normal metrics show nonzero updates. User versions JAX0.4.13/Optax0.1.4/TFP0.19. Standalone bounded-distribution scans do not reproduce the failure. Local old-library probe uses JAX0.4.18 because Windows0.4.13 jaxlib wheel unavailable; this is not an exact GPU reproduction.

**Design:** Save pre-update variables, actual batch, incoming recurrent carry, exact PRNG key and current metrics/health, resolved config/spaces and library/source fingerprints into a uniquely named failure directory. Restore the entire pre-update host variable tree on fatal failure; append capture path or capture I/O failure to the original numerical exception. Keep the normal path and FP16 retry unchanged. A standalone replay command reconstructs the agent and replays once using the saved inputs; optional platform/version overrides are explicit. Only replay diagnostic class statistics use safe denominators so empty-class NaNs do not hide the actual gradient operation. Production balance_stats remains unchanged.

- [x] RED/GREEN: failure bundle roundtrip, unique paths, metadata, atomic write errors.
- [x] RED/GREEN: actual wrapper snapshots pre-update inputs/state, restores pre-update variables, preserves original error if capture fails; no capture on healthy calls.
- [x] Implement replay CLI with version/source/single-device compatibility checks and NaN/Inf debug; reject unavailable snapshot data clearly.
- [x] Verify JIT optimizer regressions, CPU real-agent capture/replay smoke, adapter tests, Python3.8 compatibility; independent review and cumulative Dreamer-only ZIP.

Constraints: no distribution/architecture/reward/loss objective/learning-rate edits without a demonstrated root cause; do not change configs.yaml, CARLA, checkpoints or user metric logs. This deliverable localizes the original operation; it must not claim the original NaN has been eliminated. Work in approved dirty workspace with before snapshots, no commits or worktree movement.

- Final verification:27 numerical/JIT/capture tests pass with no skips;8 adapter tests pass; real tiny model capture+separate-process replay passes and injected encoder NaN is localized. Python3.8 compilation passes. Independent review found no remainingImportant/Criticalissue after devicefidelity/initializer GPUmemory fixes.
- Package:11-file Dreamer-only cumulative ZIP verified against source. No userconfig, reward/cosimfiles, checkpoints, failurepayloads or dependencies included. Original targetGPU NaN root operation remains unknown pending captured failure.
