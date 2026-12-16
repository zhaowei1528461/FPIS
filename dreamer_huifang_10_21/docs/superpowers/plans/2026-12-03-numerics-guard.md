# Numerical update guard and NaN localization

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans inline, with one fresh independent review at the end.

**Goal:** Prevent nonfinite FP32/FP16 optimizer updates from corrupting parameters/state, and localize the first invalid training/policy stage before an invalid action reaches CARLA.

**Architecture:** Transactional update helper using JAX cond preserves the existing Optax state schema and rolls back candidate parameters plus optimizer state on nonfinite loss/gradients/updates/state. Host policy checks identify field paths; compiled encoder/latent markers and per-optimizer diagnostic flags are checked every training call, before metrics subsampling. Fail fast for FP32 bad updates and unrecoverable FP16 errors; retain normal FP16 dynamic loss scaling retries above its minimum.

**Tech Stack:** Existing Python/Ninjax/JAX/Optax; NumPy host checks; unittest, CPU JIT regression tests.

**Spec:** User approved the three-point proposal in prior reply: guard all precisions; identify the first bad optimizer/layer every update; validate observations/latent/actions without substituting NaN actions. New FP32 log only contains3 finite training windows through12197; exact first failing operation is not yet known. This is protection/localization, not proof of a resolved learning objective.

## Global constraints

- Preserve user configs/rewards/scenarios and all prior cosim changes. Do not change learning rate, precision defaults, action/observation dimensions, loss objective or action masking.
- Bad optimizer steps retain both parameters and Adam state; finite-gradient norm overflow and overflow of candidate updates/parameters/state also reject.
- Keep Optax state schema to permit compatible checkpoints; existing already nonfinite checkpoints are diagnosed, never sanitized.
- Do not replace invalid actions/weights/observations with finite values or permit invalid transitions into replay.
- Existing intentionally empty-class diagnostic NaNs must not trigger training guards.
- Use approved in-place edit workflow with exact before snapshots because repo has extensive unrelated dirty files; do not reset/commit/move them. Worktree creation is not necessary for these scoped edits.
- Isolated CPU test dependencies under analysis/nan_guard_2026-12-03, no global environment changes. Python3.8 syntax compatibility retained.

## Review focus

- Cond branches have identical trees/dtypes under real JIT and pmap.
- Rejected step cannot advance Adam moments/counters or leak nonfinite weights after1000 failures.
- Every train call checks compact diagnostic flags even on metrics_every-skipped steps.
- Inference identifies invalid encoder/latent versus output/state; all reserved diagnostics removed before Driver/environment dispatch.
- Loss scaling logs include unscaled loss; raw finite loss with finite gradients remains numerically identical to baseline optimizer.

## Tasks

- [x] RED/GREEN helper tests: good Adam parity; invalid loss/one gradient/finite huge norm/candidate parameter or Adam overflow; both precisions; rejection preserves state; JIT and repeated failures.
- [x] Integrate helper into jaxutils Optimizer; preserve loss key and add unscaled/scaled loss, finite flags, gradient/update norms and first offending parameter mapping.
- [x] RED/GREEN host checks and JAXAgent integration: nested input/output/state paths; ignore diagnostic-only class NaNs; train checks each call with optimizer identity; encoder/latent stage markers.
- [x] Full numerical/JIT tests, existing relevant adapter/driver tests, fresh review; compile with Python3.8 and package a Dreamer-only ZIP plus deployment/verification instructions.

## Ledger

- Before snapshots saved in analysis/nan_guard_2026-12-03/before. User authorization already covers the design; continue without a second approval round.
- Original FP32 optimizer has no finite guard; original FP16 wrapper can accept persistent bad gradients after1000 rejected steps. Outer transaction will cover both while preserving schema.

- RED/GREEN evidence: old realFP32 Ninjax optimizer injected NaNs into weights; protected version retains params+Adam. Added/fixed review findings for finite FP16 grad norm overflow and multi-optimizer aggregation, and exact Q loss key selection. All18 numerical regression tests passed on CPU JAX0.4.35/Optax0.2.4/TFP0.25.
- Full tiny FP32 Dreamer smoke passed:3 traincalls, finitepolicy action, reservedmarkers removed, actual encoder kernel corruption localized before dispatch. Existing adapter8, policy timing3 and process cleanup3 tests passed. Python3.8 compilation passed.
- Ruling: deliver requested in-place patch ZIP, preserve dirty branch as-is; no merge/commit/push needed. Sources zippedbyte-for-byte; no configs, rewards, cosimfiles, checkpoints or testdependencies included.
