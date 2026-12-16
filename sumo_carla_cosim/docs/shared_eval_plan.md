# Reuse one of two training environments for evaluation

Scope: Nanhu co-simulation keeps two process-backed training workers (RPC 2000,
2010). Evaluation borrows worker 0, creates no worker or server, and uses only the
main policy. Single-environment dual allocation and actor/critic losses stay as-is.

Plan:
- [x] Add failing tests for borrowed ownership, complete episode boundaries,
  replay isolation, paused worker continuity, and failed evaluation cleanup.
- [x] Add a shared-evaluation helper which drains worker 0's training episode,
  pauses the batch, evaluates through a non-owning one-worker view, and restores
  the training scenario cursor. Evaluation prefill must also finish episodes.
- [x] Add adapter phase controls, preserving sequential/random scenario state
  and isolating evaluation logs. Reuse the existing two process handles.
- [x] Wire the training entry and drivers; default Nanhu to two workers with
  reuse enabled. Keep separate evaluation as the default for other tasks.
- [x] Add targeted, backed-up installer edits and integration payloads; verify
  fresh installation, upgrade and idempotency, and refresh deliverable ZIPs.
- [x] Run actual Embodied tests including process-backed bicycle interaction.

Evaluation may be delayed until worker 0 finishes its current episode. During
that drain, normal training callbacks still execute. Worker 1 is paused only
while evaluation owns worker 0; its environment and recurrent state are retained.
Evaluation uses worker 0's configured scenario subset with its own cursor/RNG.
No checkpoint contains a running physical world; existing replay/checkpoint
semantics remain unchanged. CARLA integration requires validation on the target
machine; bicycle tests establish control flow and replay boundaries only.
