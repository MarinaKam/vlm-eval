# Spec: `--version` flag for the vlm-eval CLI
Spec ID: SPEC-2026-12-22-version-flag
Status: draft
Supersedes: none

## Problem and user

A user of the `vlm-eval` command (installed through the `[project.scripts]` entry
`vlm-eval = "vlm_eval.cli:main"`, `pyproject.toml`) has no way to ask which version is installed.
The version is written in one place, `pyproject.toml` (`version = "0.1.0"`), and no code reads it
(no `importlib.metadata` or `__version__` anywhere under `vlm_eval/`). The CLI parser is built in
`build_parser()` (`vlm_eval/cli.py:1667`) with `p.add_subparsers(dest="cmd", required=True)`
(`vlm_eval/cli.py:1675`), so a bare `vlm-eval` with no subcommand exits with an argparse usage
error, and there is no global flag besides `--help`.

Knowing the installed version matters when a published figure, a bug report or a run folder has to
be tied to the code that produced it.

## Goals / Non-goals

Goals
- `vlm-eval --version` prints `vlm-eval <version>` to stdout and exits with code 0, with no
  subcommand given.
- The version shown is read from the installed package metadata of the distribution `vlm-eval`, so
  `pyproject.toml` stays the only place the version is written.
- A plain checkout without installed metadata still answers, with `vlm-eval unknown`, and exit 0.

Non-goals
- No short flag `-V`.
- No `--version` on individual subcommands (`vlm-eval run --version` is not added).
- No git commit SHA, build date, Python version or dependency versions in the output.
- No version constant (`__version__` or similar) duplicated in code.
- No change to any existing subcommand, its arguments, its defaults or its behaviour; the bare
  `vlm-eval` invocation keeps its current usage error.
- No README change: the README "Commands" table (`README.md:101-125`) lists subcommands only and
  documents no global flags, so there is no list the new flag would belong to. `--help` output
  lists the flag automatically.

## User stories

- US-1: As a user of an installed vlm-eval, I want `vlm-eval --version` to tell me the version, so
  that I can tie results and bug reports to a release.
- US-2: As a developer running from a plain checkout without installed metadata, I want
  `--version` to answer honestly instead of crashing, so that the flag is always safe to call.

## Acceptance criteria (EARS)

- AC-1: WHEN the user runs `vlm-eval --version` with the package installed, the system shall write
  exactly one line `vlm-eval <version>` to stdout, where `<version>` is the version recorded in the
  installed metadata of the distribution `vlm-eval`, and exit with code 0.
  Observable: calling `cli.main(["--version"])` raises `SystemExit` with code 0 and the captured
  stdout equals `vlm-eval <importlib.metadata.version("vlm-eval")>` followed by a newline; stderr is
  empty. Covers: US-1
- AC-2: WHEN the user runs `vlm-eval --version` without any subcommand, the system shall print the
  version and exit 0 instead of reporting the missing required subcommand.
  Observable: `cli.main(["--version"])` exits with code 0 and stderr does not contain
  "required"; no subcommand handler runs. Covers: US-1
- AC-3: IF the package metadata for the distribution `vlm-eval` is not found, THEN the system shall
  write `vlm-eval unknown` to stdout and exit with code 0.
  Observable: with the metadata lookup made to raise `PackageNotFoundError` (monkeypatched in the
  test), `cli.main(["--version"])` exits with code 0 and the captured stdout equals
  `vlm-eval unknown` followed by a newline. Covers: US-2
- AC-4: The system shall take the version only from the installed package metadata; the version
  string shall appear in no source file of the `vlm_eval` package.
  Observable: with the metadata lookup monkeypatched to return a sentinel such as `9.9.9-test`,
  `cli.main(["--version"])` prints `vlm-eval 9.9.9-test`; a search of `vlm_eval/` for the literal
  `0.1.0` finds nothing. Covers: US-1
- AC-5: WHEN any existing subcommand is invoked with its existing arguments, the system shall parse
  and dispatch it exactly as before this change.
  Observable: the existing pytest suite (`tests/`, for example `test_cli_wiring_end_to_end` in
  `tests/test_e2e.py:207`, which calls `cli.main(["run", "stub", "tagging", "--no-logprobs"])`)
  passes unchanged; `build_parser().parse_args([])` still raises `SystemExit` with a non-zero code.
  Covers: US-1
- AC-6: WHEN the user runs `vlm-eval --help`, the system shall list `--version` among the
  top-level options.
  Observable: captured stdout of `cli.main(["--help"])` contains `--version`. Covers: US-1

## Edge cases

- EC-1: Running from a plain checkout (`python -m vlm_eval.cli --version`) with no installed
  metadata — AC-3.
- EC-2: Bare `vlm-eval` with no arguments — AC-5 (keeps today's usage error; not turned into a
  version print).
- EC-3: `--version` combined with a subcommand after it, e.g. `vlm-eval --version status` —
  accepted: argparse acts on the top-level `--version` as soon as it is parsed and exits 0 before
  the subcommand runs; this is standard argparse behaviour and needs no separate requirement.
- EC-4: `--version` placed after a subcommand, e.g. `vlm-eval status --version` — accepted:
  per-subcommand `--version` is a non-goal; the subcommand parser reports an unrecognised
  argument as it does today.
- EC-5: Installed metadata older than `pyproject.toml` (editable install not re-synced after a
  version bump) — accepted: the flag reports what is installed, which is the intended meaning;
  re-installing refreshes it.

## Non-functional requirements

- NFR-1 (offline tests): the tests for AC-1 to AC-6 shall run in the existing pytest suite
  (`testpaths = ["tests"]`, `pyproject.toml`) without network access, model weights, a running
  backend or the dataset, following the existing convention of calling `cli.main([...])` and
  asserting on `pytest.raises(SystemExit)` and `capsys` (`tests/test_e2e.py:207-241`,
  `tests/test_e2e.py:287`).
- NFR-2 (no new dependency): the feature shall add no runtime or dev dependency;
  `importlib.metadata` is in the standard library for the supported `requires-python = ">=3.12"`.

## Cross-module interactions

none (single module: the CLI entry point in `vlm_eval/cli.py`).

## Provenance

| Input | Source | Producer | Freshness | Missing / degraded |
|---|---|---|---|---|
| Version string | installed package metadata of distribution `vlm-eval`, read via `importlib.metadata` | the package build/install from `pyproject.toml` `version` | the version at the last install (`uv sync` / `pip install`) | `PackageNotFoundError` → `vlm-eval unknown`, exit 0 (AC-3) |

## Contracts

CLI contract added:

| Invocation | stdout | stderr | Exit code |
|---|---|---|---|
| `vlm-eval --version` (metadata present) | `vlm-eval <version>\n` | empty | 0 |
| `vlm-eval --version` (metadata missing) | `vlm-eval unknown\n` | empty | 0 |

The program name in the output is `vlm-eval`, matching `prog="vlm-eval"` (`vlm_eval/cli.py:1674`).
No other command, flag, exit code or output changes.

## Untrusted inputs

none. The only input is the local package metadata written at install time; it is printed, never
executed or interpreted.

## Open questions

none.
