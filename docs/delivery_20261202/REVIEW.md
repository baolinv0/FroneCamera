# Independent Critic record

## IQA Critic R1

Reviewer: separate non-editing agent `review_iqa_r1`.

Verdict: **PASS_TO_EVALUATOR**. Open P0/P1/P2: **0**. No findings requiring remediation.

Reviewed all IQA changes against `186260951f2bbe113cd62a3b9c77924af4d57b50`,
including standalone P1/P2 ports, decoder conflict resolution, ROI correction,
version-comparison CLI, training admission, blind-review routes, lineage binding,
calibration and existing test changes.

Independent execution: **195 passed**, no skips, 12.90 s. The subset covered
version coverage, decoder/ROI behavior, blind-route isolation, run binding,
changing inputs, score units, calibration and splits. Additional malformed
candidate/healthy sibling, summary exclusion and symlink output-protection probes
passed. Historical fixture changes strengthen result binding and declared score
schemas; no weakened assertions, removed tests or changed historical prompts
were found.

`COMPLETE` means comparison coverage, not image quality or training admission.
Missing/rejected evidence is explicit and is not filled with zero. Human
confirmation, split and source/candidate-byte gates remain in formal training
export. Real-model accuracy and training benefit are unverified.

## FrontCamera / integration Critic R1

Reviewer: separate non-editing agent `review_front_r1`.

Verdict: **PASS_TO_EVALUATOR**. Open P0/P1/P2/P3: **0**.

Reviewed Front metrics, shared IQA bridge, actual pipeline, model adapter,
cross-scene inference, new regression tests, CI changes and branch instructions.

Independent execution: **106 passed**, no skips, 21.58 s. Direct uint8/uint16/float
Y/Y′ numerical probes and anonymized shared-core evidence/reference validation
also passed. Source-read mismatch becomes NOT_COMPARABLE before model calls;
the confirmed checksum rejects a restored intermediate substituted metric read.
Core linear Y supplies objective support, and a group with missing/mixed current
linear measurements is not aggregated as if its units agreed.

Both Critics left all product files, tests and evidence unchanged. No Critic
remediation round was needed. The earlier NPY error-precedence compatibility
failure was fixed by the Builder at the Mechanical Gate, preserving both resource
guards and all historical tests, before Critic review.

Final acceptance belongs to a fresh Evaluator after hosted checks and delivery
verification; these Critic verdicts alone are not a completion claim.
