# Experiment: one retry after a failed draft

Branch `finalization-retry`. Written **before** any measurement.

## Problem

All four recorded rejections (October live runs and the December replay
baseline) failed a deterministic Python check (`quote_mismatch` or
`synthesis_format`), not the semantic verifier. When that happens the whole
answer is discarded, and the run's research calls are wasted. The October
`python_313` rejection did not recur when the same evidence was replayed, so
these failures look like model variability rather than bad evidence.

## Change

If a draft fails a deterministic check, the answer is drafted once more with the
same prompt and a newly authorized synthesis + verifier pair. The second draft
must pass every check. Verifier rejections are never retried. Details:
[ARCHITECTURE.md](ARCHITECTURE.md#one-retry-after-a-failed-draft).

Rejected alternatives: cutting the failed claim out of the answer (claims are
often half-sentences, so removing one can break the prose) and dropping only
bad quotes (helps only claims with two or more quotes).

## Already met offline

23 tests prove: at most one retry; only after `quote_mismatch` or
`synthesis_format`; only with budget for a full pair; the second prompt is
identical and contains nothing from the failed draft; nothing from the failed
draft survives; replays apply the same rule as the graph.

## Measurement

On the frozen October evidence, with the current branch:

```powershell
python -m research_agent.replay --from reasons --label replay-retry --runs 3
```

36 replays (12 inputs x 3). Compared with the baseline `replay-baseline-d17838a`
(24 replays, 23 verified, 1 `synthesis_format` rejection).

## Success criteria

- **A. No harm:** at least 34 of 36 replays verified (the baseline rate was
  23 of 24).
- **B. The retry rescues answers:** of replays whose first draft failed a
  deterministic check (`retry_reason` set), at least half end verified. Judged
  only if at least 2 such replays occur; with fewer, B is reported as "too few
  failures to judge".
- **C. Cost stays small:** on average at most 2.5 AI calls per replay.

## Decision rule

Merge if A and C are met and B is met or too few failures occurred to judge it.
Do not merge if A or C fails, or if B is judged and fails.

Limits: one model (Gemini 3.5 Flash-Lite), 12 inputs, failures are rare, so
B will rest on a small number of cases.
