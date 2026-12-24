# Workflow retro ledger

One line per `/workflow-retro` run, appended by `node "${CLAUDE_SKILL_DIR}/scripts/retro.mjs" --ledger`.
Workflow identifies the repository-relative spec or plan path passed as --label. Compare runs of the same artifact.
Parallelism is the sum of agent active time divided by the workflow window: above 1 the agents overlapped, below 1 the run waited.

| Date | Workflow | Agents | Total tokens | Cost | Cache % | Resumes | Tool calls | Parallelism | Top recommendation |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| 2026-12-23 | docs/specs/version-flag.md | 2 | 865,819 | $1.10 | 82.6% | 0 | 27 | 0.96 | Let spec-creator and implementation-planner run on sonnet for small features \(agents/*.md:4 model: opus\); est. ~$0.27 of $1.10 saved |
| 2026-12-23 | docs/plans/version-flag.md | 1 | 637,102 | $0.3840 | 87.9% | 0 | 18 | 0.84 | run-plan SKILL.md:145-155: run the Step 5 review even when checks are not verified, passing 'not verified:  reason ' as evidence; the skipped review needed a third session |
