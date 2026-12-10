# Experiment: "Supported by N sites" labels (did not work)

Branch `corroboration-labels` (`0181bb2`), live runs on 10 Dec 2026. Not merged.

## Why

The October evaluation showed that "verified" means a quote really exists and
supports its claim, not that the source is right: one blog's mistake about
CUBIC ("binary search increase") appeared, with valid citations, in 12 of 12
verified CUBIC answers. An AI contradiction check did not catch it (0 of 4).
The idea here: show how many different websites back each claim, so a claim
resting on one site is visible.

## A simple count alone would not work

In both saved October CUBIC runs, every claim cited exactly one website,
correct claims included, although Wikipedia and the Systems Approach book were
in the evidence. The answer writer cites one piece of evidence per claim. A
plain count would label every claim "1 site". The real problem is finding which
other evidence states the same fact.

## Design (option B of three)

- The semantic verifier also received every evidence excerpt and, per claim,
  named OTHER excerpts stating the same fact (`also_supported_by`).
- Advisory only: Python dropped unknown, own and repeated handles instead of
  rejecting the answer, so a mistake could only lower a count, and it never
  affected whether an answer was accepted.
- `Citation.corroborated_by` stored trusted Evidence IDs; `corroboration.py`
  counted distinct sites (hostname without `www.`).
- Labels in both apps, the text export and the CLI; live metrics for the share
  of one-site claims and of known-wrong claims labelled "1 site".
- Rejected alternatives: (A) ask the writer to cite every supporting source —
  more exact quotes means more all-or-nothing rejections; (C) pure word
  matching — misses paraphrases.
- 34 new offline tests; full suite 2,494 passed.

## Success criteria, set before measuring

1. The wrong CUBIC "binary search" claim is labelled 1 site in at least 3 of 4 runs.
2. Correct claims that several sites state mostly get 2+ sites.
3. No more rejections and no extra AI calls.

## Result: 4 CUBIC runs (Flash-Lite, Standard depth)

| Criterion | Result |
|---|---|
| 1 | Not testable: the wrong claim did not appear in any run |
| 2 | **Failed:** 15 of 17 claims labelled "1 site" |
| 3 | Met: 4 of 4 verified, no extra AI calls |

- **Criterion 2.** In every run the key facts were stated by 2 to 5 different
  sites in the evidence ("cubic growth function" by 2–4, "linear growth" by
  2–5, keyword check plus reading). The verifier named corroborating evidence
  once across all 17 claims, and that excerpt was from the same site. The two
  "2 sites" claims came only from the writer citing two sources itself.
- **Criterion 1.** Search results have drifted since October: the blog behind
  the CUBIC error no longer appears, so no answer contained the wrong claim.
- The second part of the batch (the other 7 questions, once each) saved no
  runs; the provider most likely refused. Not re-run, since criterion 2 had
  already failed.

**Decision:** do not merge. A label that is nearly always "1 site" warns about
nothing.

## Lessons

1. **A second task piggybacked on the verifier gets ignored.** This is the
   second time (the October contradiction check was the first). Flash-Lite
   concentrates on its primary job of judging each claim's own quote.
2. **Live search drift can delete a test case.** The failure that motivated
   the experiment is gone from today's results. To test one component, replay
   it on frozen, saved evidence instead of fresh searches.
3. **Pre-set criteria worked again:** well-tested offline code still failed
   its live criterion, and was not shipped.

## If revisited

- Build a replay harness that runs only the verifier (or another step) on
  saved October evidence, so the CUBIC case is fixed and runs are comparable.
- Try deterministic matching (option C) on saved runs first: no AI calls, and
  measure its false agreements by reading.
- A dedicated corroboration call would cost one more AI call per run and a
  change to the finalization reserve; only worth it if the replay shows the
  model can do the task when it is the only task.
