# Workflow retro: version-flag

Condensed report of `/sdd-engineering:workflow-retro --deep` (plugin 1.1.1), 2026-12-23. The numbers come
from the skill's script, which reads the session journals. The same runs are in [ledger.md](ledger.md).

## Metrics

| Session | Agent | Model | Active | Tool calls | Total tokens | Cache % | Failures | Cost |
|---|---|---|---:|---:|---:|---:|---|---:|
| Spec and plan | main | Sonnet 5.5 | 2m 41s | 5 | 322,238 | 79.1% | 0 | $0.3146 |
| Spec and plan | spec-creator | Opus 5.5 | 49s | 4 | 194,875 | 81.2% | 0 | $0.3108 |
| Spec and plan | implementation-planner | Opus 5.5 | 1m 32s | 18 | 348,706 | 86.7% | 0 | $0.4764 |
| run-plan | main | Sonnet 5.5 | 25s | 6 | 412,326 | 91.7% | 1 tool error | $0.1750 |
| run-plan | implementer | Sonnet 5.5 | 31s | 12 | 224,776 | 80.9% | 1 tool denied | $0.2090 |

Both sessions together: $1.48 and about 1.50M tokens. The later session with the reviewers is not included.
Prices are the official list prices; the cache-write price of the run-plan session is a blend of the
one-hour rate (main) and the five-minute rate (implementer).

## Analysis

- **Went wrong:** the run-plan session never ran its review step. The project's packages were not installed,
  so there were no test results, and the session skipped the review instead of running it with
  "not verified" as the evidence. The reviewers had to be started in another session.
- **Hard:** the planner was the most expensive agent and had the most tool calls.
- **Easy:** no agent had to be corrected or resumed, and each one wrote only its expected files.
- **Duplicated:** the main session read `cli.py` and `pyproject.toml`, then the planner read them again.
- **Missing tool:** the implementer tried to append to a test file through the shell, was refused, and
  used the edit tool.

## Recommendations

These are proposals for the plugin. None of them is applied yet.

1. `run-plan`, step 5: always run the review, and pass "not verified" with the reason when there are no
   test results. Evidence: the skipped review needed one more session.
2. `run-plan`, step 2: when dependencies cannot be installed, stop before the code is written and return
   the install command. Evidence: the code was written with no tests available.
3. Use Sonnet for the spec and the plan of small features. Evidence: the two Opus agents cost $0.79 of
   $1.10; the estimated saving is $0.27 per run. The risk is a weaker spec on harder features.
4. `implementer`: change files only with the edit tools, never through the shell. Evidence: one refused call.
