# Standalone IQA workflow implementation

## Current state

The standalone package already supports manifest comparisons, multiple version folders, risk/representative audit sampling, and human-confirmed training admission. These remain separate from Front API/database dependencies.

## Gaps and bounded scope

- A baseline scene with no candidate is absent from comparison CSV; its missing source is also absent from JSON accounting.
- Version comparison produces no coverage summary, so zero comparisons can appear to be a normal completed batch.
- Comparing rendered versions requires a source directory even when source lineage is unavailable and callers only need measured output differences.
- CLI output can overwrite a declared image or its manifest.

INT-001/002/014: retain existing APIs and CSV columns; add complete coverage accounting, missing rows, per-version finite metric summaries, an optional source root, and opt-in strict coverage failure. INT-005: keep training export and real-human-confirmation gates unchanged; no proxy-derived quality labels or automatic KEEP decision.

## Verification plan

Add regression probes for partial/zero coverage, candidate-only scenes, invalid candidate isolation, deterministic finite summary aggregation, optional source, strict CLI failure, and source/manifest output protection. Run existing comparison and candidate/training tests. Independent review is required after implementation.

## Implemented behavior and evidence

- `compare_version_folders`: optional source root; rejects empty/repeated candidate roots; accounts for missing candidates and supplied source on every baseline path, including zero-comparison scenes. Adds COMPLETE/PARTIAL/NO_COMPARISONS and denominator-aware per-version coverage, rejected/review counts and measured delta statistics. Rejected comparisons are excluded from statistics, missing values never become zero. Complete coverage does not mean all dimensions are observable or indicate aesthetic quality.
- CSV includes MISSING rows. `--require-complete` writes evidence then returns 3 on incomplete coverage, rejected/invalid evidence or zero comparisons. Existing default return codes remain compatible.
- CLI protects declared image/manifest inputs against output overwrite, including resolved symlink and existing hard-link aliases.
- `packages/iqa/docs/WORKFLOWS.md` documents both installation layouts, comparison meanings, and existing model-suggestion / human-confirmed training admission. No training admission gate changed.

Executed from `packages/iqa` on Python 3.12.16:

```text
python -m ruff check src/qwen_tmqa/comparison_cli.py tests/test_version_batch_coverage.py
All checks passed!
python -m pytest -q tests/test_comparison_cli.py tests/test_version_batch_coverage.py tests/test_candidate_cli.py tests/test_candidate_contract.py tests/test_candidate_selection_integrity.py tests/test_training_export.py
76 passed, 1 dependency deprecation warning in 1.89s
```

The first combined test invocation from repository root found a pre-existing cwd-sensitive config fixture; rerunning from the package working directory above passed all tests. No test or threshold was weakened. Full-package/full-Front build, independent review and hosted CI are orchestrator responsibilities. Real model accuracy and training benefit remain unmeasured.
