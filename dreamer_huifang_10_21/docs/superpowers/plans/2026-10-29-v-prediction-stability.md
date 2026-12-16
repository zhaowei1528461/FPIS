# Direct trajectory sampling stability follow-up

Scope: continue the already-authorized Stage4 direct-trajectory integration after the user supplied the real32-update validation report. The v-prediction option is the agent's implementation choice for the observed numerical sensitivity, not a new route selected by the user. Frozen data/splits/normalizers, original Dreamer code and existing epsilon checkpoints remain untouched.

Evidence: user real val32 meanADE27674.91m vs constant-velocity1.7763m, motion and road rates0. Local fixed real train batch8 reproduces approximately28907m at32 updates. A label-aware analytic oracle (algebra test only) recovers known trajectories with max normalized error below1e-8 for DDIM20/DDIM100/DDPM100. At1024 fixed-batch epsilon updates, meanADE remains8484m; DDIM100/DDPM100 also fail at kilometre scale. Coordinate round trips are about1e-6m. The100-step cosine terminal alpha_bar is2.42857e-7; epsilon-to-x0 output error amplification is2029.2.

Approaches considered: more epsilon updates alone (does not remove conditioning of x0 reconstruction); clipping/projecting candidates (can hide numerical failure and alter motion without a learned model); optional v-prediction (same network, noise process and data, bounded x0 reconstruction coefficients). Choose the third as an explicit training option, retain epsilon as the default for compatibility. This is an implementation correction within the approved direct trajectory route, not a request to change the task or reapprove data preparation.

Design: v = sqrt(alpha_bar)*noise - sqrt(1-alpha_bar)*x0. Decode x0 = sqrt(alpha_bar)*xt - sqrt(1-alpha_bar)*v, epsilon = sqrt(1-alpha_bar)*xt + sqrt(alpha_bar)*v. Training targets and DDPM/DDIM conversion switch together. Checkpoints save prediction_type; absent field means epsilon. No post-hoc clipping, schedule truncation, refit or future conditioning. Report generic diffusion_prediction_loss and prediction_type; keep noise_prediction_loss as the epsilon-only legacy alias (null for v).

- [x] RED tests: exact target/loss, inverse conversion, terminal perturbation sensitivity, full oracle samplers, invalid types, real-loader v workflow, legacy epsilon checkpoint compatibility.
- [x] Minimal model/CLI/metric implementation and focused GREEN tests.
- [x] Repeat controlled fixed-batch real comparison at0/32/128/256/512/1024 updates; preserve the difference from independent validation. Do not claim motion validity or generalization solely from reduced displacement.
- [x] Run full project suite in the composed existing Torch environment; independent read-only review and regress important findings if any.
- [x] Build/check a narrowly scoped update patch against captured original files; provide new server command with existing GPU process-level library-path workaround.

Verification runtime: existing Python3.8.20/Torch2.3 CPU. Only full legacy tests need base site-packages in process PYTHONPATH. Server GPU and full951 pool remain unavailable locally.

Execution ledger:4 new diffusion regressions and2 workflow failures observed RED (missing prediction type/conversion, absent rejection, CLI flag missing, legacy type missing); focused11 diffusion and6 workflow tests GREEN. Full187 tests passed in41.227s. Controlled fixed-batch8 at1024 updates: epsilon DDIM20 meanADE8484.456m; v3.7681m, minADE1.7879m; both sampled motion validity0. No clipping or projection was introduced.

Additional compatibility evidence: actual pre-update real epsilon checkpoint reloaded by the updated code. All selected scalar metrics and exported target_states/target_history exactly match the old records. Real localH11/F30 v CLI32 steps saved/loaded and sampled/exported successfully; explicitlytrain-only, no independent validation. Newv sampling stillmotion0, meanADE16.87m at32 updates.

Ruling: the workspace now has a Git repo onmain (older session context said no Git); compare the captured six-file baseline and read-onlygitdiff rather than rewrite branch/index state. Preserve user-visible working files and original artifacts. Tracked pyc changes are runtime cache products, excluded from delivery. No AGENTS.md was found. Final reviewer was notified of the corrected repo state.

Final read-only review review_v_prediction_update: no Critical/Important/Minor findings; independently reran5 targeted tests, all passed in0.268s. DeclinedGPU numerical behavior, full951 generalization, simulator/physical acceptance, and archive packaging; parent accepts the first3 as documented external limitations and verified the archive separately.

Delivery: artifacts/stage4_v_prediction_update.zip (20090bytes), containing the six-file modification +one new guide patch, README and detailed evidence. GNU patch dry-run and actual application to captured baseline both returned0; all7 applied files equal the tested working sources. ZIP CRC passed, original frozen data/source hashes unchanged, legacy epsilon metrics and exported arrays exactly preserved. gitdiff--check returned0 with only the existing autocrlf advisory. Exact server commands are in docs/stage4_sampling_stability.md. No model-quality success or full real validation is claimed.
