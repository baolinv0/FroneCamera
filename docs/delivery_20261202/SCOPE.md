# IQA and FrontCamera delivery — 2026-12-02

## Authorization and baseline

The current human request authorizes standalone IQA training-data screening and
algorithm-version comparison, shared-core FrontCamera evaluation, parallel
Builders, independent non-editing review, remediation and upload to GitHub.
It does not authorize merging a release into `main`.

The uploaded Qwen-TMQA 0.2 baseline remains human-frozen. All eight bound source
hashes were verified against the uploaded manifest. The attached sources are
already archived under `docs/integration/legacy_project_sources`; their
requirements, thresholds, prompts and approval records are unchanged. The
FrontCamera integration task is scoped by the current request and the existing
INT-001..INT-015 contracts in `docs/integration/DESIGN.md`.

Selected code baseline: `186260951f2bbe113cd62a3b9c77924af4d57b50`
(`feature/iqa-frontcamera-integration-20261005`), rather than the documentation-only
`main`. Port standalone fixes `92b6403` and `bbf4d34`, preserving the integration
branch's ICC normalization when resolving the NPY-loader conflict. The separate
October evidence-upgrade branch supplies inspection findings; replacing the
integrated pipeline wholesale would lose existing run/publication protections.

## Bounded implementation and acceptance

| Work | Owner | Requirements | Required behavior |
| --- | --- | --- | --- |
| IQA pixels/ROI | Core Builder | INT-003/004/014 | Bounded NPY decoding, preserved precision/orientation/color policy, valid ROI evidence and isolated invalid assets |
| Independent screening/comparison | Workflow Builder | INT-001/002/005/014 | Exact version correspondence, explicit missing/invalid evidence, useful coverage/delta output, unchanged human/split admission gates |
| Front evaluation | Pipeline Builder | INT-008/009/010/011/013/014 | Actual shared-core use, traceable evidence, invalid evidence cannot support claims, existing privacy/run/report gates retained |
| Integration | Parent | INT-014/015 | Full regression, package/CLI/UI/runtime checks, independent Critic and fresh Evaluator, GitHub branches without main merge |

Builders record current state, defects, changes and commands separately. New
tests target changed behavior; historical tests are retained. A fresh non-editing
Critic assesses the final diff and executions, sends actionable findings back to
the responsible Builder, and a fresh Critic verifies remediation. Maximum three
normal rounds; recurring blocking design defects are reported rather than
concealed. A fresh Evaluator adjudicates after Critic PASS_TO_EVALUATOR.

## Evidence boundary

Tests use synthetic image fixtures and mocked/heuristic providers. These establish
software behavior, source binding and workflow operation. Real VLM accuracy,
human preference agreement, phone-image coverage and downstream training benefit
require separate real-image/human experiments and are not claimed here.
