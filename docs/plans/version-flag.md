# `--version` flag for the vlm-eval CLI — Implementation Plan

## Overview
`vlm-eval --version` prints `vlm-eval <version>` to stdout and exits 0 without a subcommand. The
version is read at runtime from the installed metadata of the distribution `vlm-eval`
(`importlib.metadata`), so `pyproject.toml` (`version = "0.1.0"`, line 3) stays the only place it is
written; with no installed metadata the flag prints `vlm-eval unknown` and still exits 0.
Spec: `docs/specs/version-flag.md` (SPEC-2026-12-22-version-flag, Status: draft — the requester
authorized planning it as written).

## Execution mode
single-agent — set by the user — one small change in one module (`vlm_eval/cli.py`) plus its tests;
exactly one task.

## Decisions
- Q1: Where do the tests live? → `tests/test_e2e.py`, appended next to the other CLI tests. Reason:
  `docs/design.md:203-204` says the CLI chain is driven from `tests/test_e2e.py` and "new commands
  belong there too"; the pattern is `cli.main([...])` + `pytest.raises(SystemExit)` + `capsys`
  (`tests/test_e2e.py:207-241`, `tests/test_e2e.py:287-289`). No new test file.
- Q2: How is the version wired into argparse? → the standard `action="version"` on the top-level
  parser in `build_parser()`, with the string built once at parser construction:
  `version=f"%(prog)s {_installed_version()}"`. `prog="vlm-eval"` (`vlm_eval/cli.py:1674`) supplies
  the `vlm-eval` prefix the contract requires.
- Q3: How do tests control the metadata lookup (AC-3, AC-4)? → `cli.py` imports the stdlib module
  (`from importlib import metadata`) and a small helper `_installed_version() -> str` calls
  `metadata.version("vlm-eval")` and returns `"unknown"` on `metadata.PackageNotFoundError`. Tests use
  `monkeypatch.setattr(cli.metadata, "version", fake)`; monkeypatch restores it. Because `main()`
  calls `build_parser()` on every invocation (`vlm_eval/cli.py:1929-1932`), the patched lookup is
  picked up without any caching concern.
- Q4: Unverified argparse behaviours flagged by the spec (version action writes to stdout, exits 0,
  fires before the required-subparser check, and is listed in `--help`) → not taken on trust: the
  task writes the tests first, runs them RED against the current code, then GREEN after the change.
  The GREEN run is the verification of those behaviours.
- No recommendations beyond the above (none changes the outcome for a one-task change).

## AC coverage
| AC | Tasks | Test that proves it |
|---|---|---|
| AC-1 | T1 | `tests/test_e2e.py::test_version_flag_prints_installed_version` — `SystemExit.code == 0`, stdout `== f"vlm-eval {metadata.version('vlm-eval')}\n"`, stderr `== ""` |
| AC-2 | T1 | `tests/test_e2e.py::test_version_flag_needs_no_subcommand` — `cli.main(["--version"])` exits 0, `"required" not in stderr`; `cli.main(["--version", "status"])` exits 0 with `cli.cmd_status` monkeypatched to fail if called (no handler runs, EC-3) |
| AC-3 | T1 | `tests/test_e2e.py::test_version_flag_without_metadata_says_unknown` — lookup raises `PackageNotFoundError`; exit 0, stdout `== "vlm-eval unknown\n"` |
| AC-4 | T1 | `tests/test_e2e.py::test_version_comes_only_from_metadata` — lookup returns `9.9.9-test`, stdout `== "vlm-eval 9.9.9-test\n"`; and no `vlm_eval/**/*.py` source contains the real installed version string; plus the grep in Acceptance |
| AC-5 | T1 | full existing suite `pytest -q` passes unchanged (incl. `test_cli_wiring_end_to_end`, `tests/test_e2e.py:207`, and `test_every_subcommand_defines_the_flags_its_handler_reads`, `tests/test_e2e.py:1556`); `tests/test_e2e.py::test_bare_invocation_still_requires_a_subcommand` — `cli.build_parser().parse_args([])` raises `SystemExit` with non-zero code |
| AC-6 | T1 | `tests/test_e2e.py::test_help_lists_version_flag` — `cli.main(["--help"])` exits 0, `"--version" in stdout` |

## Affected modules & contracts
- `vlm_eval/cli.py` — one stdlib import, one helper, one `add_argument` on the top-level parser.
- `tests/test_e2e.py` — six new tests appended.
- Contracts: CLI contract gains `vlm-eval --version` (spec "Contracts" table). No existing command,
  flag, default, exit code or output changes. No shared-contract package exists in this repo.

## Architecture changes
- `vlm_eval/cli.py` imports block (lines 28-33) — add `from importlib import metadata` (keep ruff
  `I` ordering: stdlib `from` imports, alphabetical; `importlib` sorts before `pathlib`).
- `vlm_eval/cli.py`, just above `build_parser()` (line 1667) — new
  `def _installed_version() -> str` with a docstring stating why the version is read from metadata
  (single source in `pyproject.toml`) and why `unknown` is returned instead of raising (plain
  checkout).
- `vlm_eval/cli.py:1674-1675` — between `argparse.ArgumentParser(prog="vlm-eval")` and
  `add_subparsers(...)`, add
  `p.add_argument("--version", action="version", version=f"%(prog)s {_installed_version()}")`.
  No short flag `-V` (non-goal). `main()` is not changed.

## Phased tasks
### Phase 1 — version flag (sequential)
#### T1 — add `--version` to the top-level parser, test-first
- Action:
  1. RED: append to `tests/test_e2e.py` the six tests named in the AC coverage table, each importing
     `from vlm_eval import cli` inside the test (local style, `tests/test_e2e.py:209`) and using
     `pytest.raises(SystemExit) as e` + `capsys.readouterr()`. For AC-3 use a fake that raises
     `metadata.PackageNotFoundError("vlm-eval")`; for AC-4 a fake returning `"9.9.9-test"`; for the
     AC-4 source scan read every `vlm_eval/**/*.py` via `Path(cli.__file__).parent.rglob("*.py")` and
     assert `importlib.metadata.version("vlm-eval")` is not a substring (stays valid after a version
     bump, unlike a hard-coded `0.1.0`). Run
     `pytest -q tests/test_e2e.py -k "version or bare_invocation or help_lists"` and record the
     output: the `--version` / `--help`-lists tests must fail (today `--version` is an unrecognised
     argument → exit 2); `test_bare_invocation_still_requires_a_subcommand` passes already (it is a
     regression guard). If the AC-3/AC-4 tests fail for a reason other than the missing flag (e.g.
     `cli.metadata` attribute missing), that is expected RED too — note it.
  2. GREEN: make the three edits in "Architecture changes". Re-run the same command; all must pass.
     This run is the verification of the argparse behaviours the spec marks unverified (stdout,
     exit 0, precedence over the required subparser, presence in `--help`). If any of them does not
     hold, stop and report — do not work around it by changing `main()` without a new plan.
  3. Run the full checks in "Testing strategy".
- Module: `vlm_eval` (CLI entry point)
- Type: core
- Skills to use: none required (Python/argparse; the listed paved-path skills target TypeScript stacks)
- Owned paths: `vlm_eval/cli.py`, `tests/test_e2e.py`
- Depends-on: none
- Covers: AC-1, AC-2, AC-3, AC-4, AC-5, AC-6
- Known gotchas:
  - The AC-1 test needs installed metadata. CI installs the package editable
    (`.github/workflows/ci.yml:37`, `uv pip install -e ".[dev]"`); locally run the suite from an
    environment where `vlm-eval` is installed, otherwise the AC-1 test and the AC-4 source scan fail
    on `PackageNotFoundError` in the test itself (not a product bug).
  - `test_every_subcommand_defines_the_flags_its_handler_reads` (`tests/test_e2e.py:1556`) walks
    `parser._actions` for `_SubParsersAction`; a top-level `_VersionAction` must not disturb it — the
    full-suite run proves this.
  - `cli.py` already has a function-local `import importlib` (`vlm_eval/cli.py:705`); the new
    module-level `from importlib import metadata` does not conflict, do not touch line 705.
  - Keep the edit minimal: no reformatting of untouched lines; `ruff format --check` must stay clean.
  - No `__version__` constant anywhere (spec non-goal, AC-4).
- Risk: low
- Acceptance:
  - `pytest -q tests/test_e2e.py -k "version or bare_invocation or help_lists"` → RED before the
    code change (output recorded), then 6 passed after it.
  - `pytest -q` → whole suite passes, no test modified other than the six added (AC-5).
  - `ruff check vlm_eval tests scripts` → `All checks passed!`
  - `ruff format --check vlm_eval tests scripts` → no file would be reformatted.
  - `git grep -n "0\.1\.0" -- vlm_eval` → no output (AC-4).
  - `git diff --stat` touches only `vlm_eval/cli.py` and `tests/test_e2e.py`.

## Testing strategy
From `docs/design.md:196-200` and CI (`.github/workflows/ci.yml:39-46`), run in an environment with
the package installed editable with the `dev` extra:
```bash
pytest -q
ruff check vlm_eval tests scripts
ruff format --check vlm_eval tests scripts
```
CI equivalents: `uv run pytest -q --tb=short`, `uv run ruff check vlm_eval tests scripts`,
`uv run ruff format --check vlm_eval tests scripts`. The suite is offline (NFR-1); no new dependency
(NFR-2: `importlib.metadata` is stdlib on `requires-python >=3.12`). `/sdd-engineering:run-plan`
records the baseline before T1 starts.

## Risks & mitigations
- argparse behaviour assumed by the spec turns out different on 3.12 or 3.14 (CI matrix) → the RED/
  GREEN tests verify it locally; CI runs both versions. Stop and re-plan on a mismatch.
- Stale editable-install metadata shows an older version (spec EC-5) → accepted by the spec; no
  mitigation in code.
- Version string containing `%` would break argparse `%`-formatting → not possible for a PEP 440
  version; no handling added.

## Out of scope
- `-V`, per-subcommand `--version`, commit SHA/build info, `__version__` (spec non-goals).
- README changes (spec non-goal; `--help` lists the flag).
- Any change to `main()` or existing subcommands.

## Red-flags check
- [x] Spec was ready (no open [NEEDS CLARIFICATION]; draft status authorized by the requester); no requirement added, dropped or reworded
- [x] No spec file created or edited
- [x] Execution mode set by the user (single-agent, one task) and the plan shaped for it
- [x] Every task has a `Covers:` line; every AC of the spec is covered by a task and a test
- [x] Dependencies form a DAG (one task, no dependencies)
- [x] Concurrent tasks have non-overlapping Owned paths (no concurrency)
- [x] Hotspot files: none of the listed kinds exist in this repo; `vlm_eval/cli.py` has one owner (T1)
- [x] Every Acceptance is measurable
- [x] No edits to existing shared contracts (CLI contract only gains a flag, called out above)
