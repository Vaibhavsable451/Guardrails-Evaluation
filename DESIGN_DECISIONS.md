# Design Decisions Brief

## Guardrail enforcement

I reject a response containing one of the listed clinical or diagnostic terms
in a next step, then make one corrective call. If the second answer still
contains a term, the pipeline returns its explicit fail-safe rather than
passing unsafe language through or trying to redact a sentence in a way that
could change its meaning. This is intentionally the same for Low and Critical:
the content boundary should not depend on the predicted tier. Any guardrail
intervention also forces human review, including when the corrected answer
validates.

The fail-safe is High, confidence 0.0, `needs_review`, and directs a caseworker
to review promptly and verify safety/location. It does not claim that the model
has established a Critical situation; the caseworker must resolve the
uncertainty. Critical predictions independently force review in code, even if
the response says otherwise.

## Fallback trust

A validated fallback response is not treated identically to a primary response:
I add `needs_review` and set `requires_human_review`. The fallback has a lower
configured transient failure rate (0.02 vs. 0.15) but a higher malformed rate
(0.25 vs. 0.05). Reliability of receiving text is not the same as reliability
of its content. The audit preserves which provider served each response, and
the cost calculation uses that provider's rates. This policy does not discard a
usable fallback result; it prevents it from silently becoming an unreviewed
field recommendation.

## Asymmetric-risk evaluation

The harness reports both overall tier agreement and Critical false negatives:
the number of gold-Critical cases predicted below Critical divided by the
number of gold-Critical cases. In this 10-case fixture there are two
Critical-labeled examples, so the count is important alongside the rate. The
fake model currently detects those two notes through its specified substring
checks; it mislabels several benign or ambiguous examples because those checks
are deliberately simple. This metric makes a missed Critical case visible even
when the overall agreement looks acceptable.

## Regression gate

If v2 raised overall agreement by four percentage points but doubled the
Critical false-negative rate, my call would be **no-go for field use** until
the Critical misses were understood and the safety metric returned to an
accepted bound. Four points on ten examples may represent only one case, while
a doubled miss rate is directly aligned with the failure mode the assignment
calls most important. I would not hide the agreement improvement: it is
evidence in v2's favor and worth investigating. But the current fixture has
only two Critical examples, so I would also rerun on a larger, reviewed
Critical-focused set before concluding either prompt is safer. The assignment's
deterministic provider ignores prompt wording, so this code's regression output
cannot itself establish a causal prompt improvement.

## Cost versus safety

I cap remediation at one validation/guardrail correction retry per triage.
Separately, the client tries the primary twice total before one fallback call.
After those bounded attempts, a malformed result or exhausted providers produce
the explicit fail-safe rather than an unbounded token or latency loop. This is
a concrete cap in `TriageAssistant(validation_attempts=2)` and
`LLMClient(primary_max_attempts=2, fallback_max_attempts=1)`. It preserves one
chance to correct formatting while ensuring repeated uncertainty reaches a
human instead of being presented as a confident recommendation.
