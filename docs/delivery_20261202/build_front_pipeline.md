# Front pipeline builder — 2026-12-02

## Current state

Base: `feature/iqa-frontcamera-integration-20261005` (`1862609`). The actual worker/API calls a pipeline bound to immutable pairing bytes, stores shared IQA device-mode output, exposes applicability to blind model passes, and gates unsupported claims. ICC normalization, all detected face boxes and publication isolation already exist. Legacy TMQA requirements and historical prompts remain untouched.

## Gaps and bounded scope

1. Front's legacy `luma_mean` measures weighted encoded sRGB (Y′), while shared IQA `mean_luminance` measures inverse-sRGB relative display luminance (Y). The payload does not name both definitions explicitly. Preserve legacy values and add separately named measured fields and formulas.
2. Scene audit currently derives `low_light`/`high_dynamic_range` labels from rendered pixels. Those pixels establish output characteristics, not capture illuminance or input scene dynamic range. Expose output observations and an explicit unknown capture challenge.
3. Frozen source validation, Front metric decoding, and shared-core decoding use separate reads. Bind each metric read to the frozen checksum, and audit the shared-core hash against the metric hash before models see inconsistent evidence. Sustained source mutation still fails the existing run binding and retry behavior remains unchanged.

## Requirement mapping and verification

- INT-003/004/008/013: measured encoded/linear definitions, shared-core agreement and hash evidence; deterministic color fixtures and mismatch probes.
- INT-009/012: no physical scene claim inferred from output rendering; audit metadata regression tests.
- INT-010/014: changed bytes fail before model calls; existing source-binding, pipeline, color and runtime suites must remain green.

No new model, calibration threshold, device ranking, ROI segmentation method, or production accuracy claim is introduced. Synthetic fixtures validate software behavior only.

## Implementation

- `imaging.py`: add `encoded_luma_mean` and `linear_luminance_mean`, preserve legacy `luma_mean`, and publish formulas and display-space scope. Rendered darkness and tonal range are observations; capture challenge remains unknown without annotation.
- `iqa_bridge.py`: preserve metric-reader source hashes and report mismatches against shared-core asset hashes. A mismatch invalidates the scene audit and prevents model claims. Model contexts carry explicit luminance definitions.
- `pipeline.py`: compare the actual metric-read source hash to the confirmed pairing checksum before models run; highest-luminance objective support uses shared-core linear Y when present.
- `vlm.py`: the demonstration adapter ranks actual shared-core linear measurements and emits an IQA reference; partial/missing shared measurements produce no invented ranking.
- `strategy.py`: current runtime cross-scene luminance uses the explicitly named linear measurement. A scene with mixed/missing linear units is not aggregated. Legacy serialized inputs retain their old read path.

## Verification

Seven new behavior tests in `tests/test_front_iqa_evidence_20261202.py`. First four tests failed against the initial code; the saturated red versus mid-gray objective-support test also reproduced the wrong support before its repair. All seven now pass.

- Full backend `python -m pytest -q`: **254 passed**, 0 skipped, 28.75 s (Python 3.12.16).
- `ruff check src tests scripts`: passed.
- `ruff format --check src scripts`: passed, 42 source/script files unchanged by formatter check.
- Expanded runtime/color/strategy/VLM regression subset: 108 passed before the last two added tests; final full suite includes all new checks.

No real model endpoint, actual camera accuracy, human quality calibration, training gain or physical HDR performance was tested. No legacy test or threshold was weakened. Independent Critic and Evaluator decisions belong to the parent workflow, not this Builder.
