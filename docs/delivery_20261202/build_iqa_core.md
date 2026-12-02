# IQA core builder — 2026-12-02

## Current state
The integration branch contains ICC-normalized device decoding. The standalone IQA branch adds bounded NPY snapshot reads, exact header/payload validation, and malformed-asset isolation. Their decoder changes overlap in a cherry-pick conflict.

## Gap and bounded scope
Combine those existing protections without dropping either color normalization or resource guards. Preserve all historical prompts, thresholds, and tests. Inspect comparison/ROI math and fix only reproducible material defects with targeted regression tests. This builder owns `asset_io.py`, `comparison.py`, and associated new core tests; CLI and Front pipeline are handled separately.

## Verification plan
Run standalone NPY guard tests, precision/orientation/color tests, comparison tests and Ruff. Record actual outcomes below; fixtures establish software behavior, not real-model accuracy.

## Implemented

- Resolved the overlapping decoder changes by keeping the standalone NPY reader/preflight and integration ICC/HEIF profile normalization. The snapshot source-byte hash, allocation limits, exact NPY payload check, ICC warning propagation, and explicit unsupported-color failures remain intact.
- Added a combined comparison regression with a real ICC-tagged PNG and a malformed NPY sibling. The normal candidate remains valid with normalized color evidence; the malformed candidate is rejected with its actual byte hash retained.
- Reproduced a baseline ROI defect: an invalid baseline face ROI with a healthy candidate ROI suppressed regional comparison but emitted no `invalid_roi_evidence` review reason. The review reason now covers invalid ROIs on either side. Existing score/quality thresholds are unchanged.

## Actual verification

Python 3.12.16, existing installed local dependencies.

1. Before the ROI fix, `python -m pytest -q packages/iqa/tests/test_decoder_integration_20261202.py` produced **1 failed, 1 passed**. The failure showed the missing baseline ROI warning.
2. After the fix, `python -m pytest -q packages/iqa/tests/test_decoder_integration_20261202.py packages/iqa/tests/test_comparison_core.py` produced **19 passed**.
3. Combined targeted verification:

```bash
python -m pytest -q \
  packages/iqa/tests/test_standalone_p2_npy_guard.py \
  packages/iqa/tests/test_asset_io_resource_guard.py \
  packages/iqa/tests/test_asset_io_precision.py \
  packages/iqa/tests/test_asset_io_remediation_r1.py \
  packages/iqa/tests/test_asset_io_heif.py \
  packages/iqa/tests/test_comparison_core.py \
  packages/iqa/tests/test_decoder_integration_20261202.py \
  tests/test_acceptance_core_color.py
```

Result: **338 passed, 1 third-party deprecation warning, 1.78s**; no skips.

4. `python -m ruff check` and `python -m ruff format --check` on `asset_io.py`, `comparison.py`, and the new test file passed.

These tests verify decoder/metric contracts and image fixtures. Real model quality and downstream training benefit are not measured by this builder. Independent review and final package-wide verification remain the orchestrator's next stages.

## Package-wide regression remediation

The orchestrator's first full IQA run exposed three legacy `test_acceptance_core_npy.py` failures: a header exceeding both resource limits reported the newly imported pixel ceiling before the existing allocation-budget error. Both limits refused the input before allocation, but the error-code contract had changed. Reordered the checks to preserve allocation-budget precedence while retaining the Pillow-compatible pixel ceiling. No historical tests or limits were changed. The new combined-decoder test now expects the retained legacy allocation-budget error.

`python -m pytest -q packages/iqa/tests/test_acceptance_core_npy.py packages/iqa/tests/test_standalone_p2_npy_guard.py packages/iqa/tests/test_decoder_integration_20261202.py`: **269 passed**. Ruff and formatting on owned files passed again. Full IQA verification is recorded below once complete.

Final package-wide rerun from `packages/iqa`: `python -m pytest -q` → **769 passed, 1 third-party deprecation warning, 51.22s**, no skips, exit 0. Raw log: `/tmp/iqa-core-full-20261202.log` in this execution workspace. This result includes simultaneous CLI-builder regressions available at test collection time.
