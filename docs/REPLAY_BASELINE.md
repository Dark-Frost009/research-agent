# Replay baseline and the deterministic corroboration plan

## Replay baseline (10 Dec 2026, commit d17838a)

`python -m research_agent.replay --from reasons --label replay-baseline-d17838a --runs 2`
replayed the 12 saved October runs that had evidence (the fake-standard
question has none), twice each, on Gemini 3.5 Flash-Lite. Only the final step
ran: 2 AI calls and about 4 seconds per replay, against about 12 calls and
40 seconds for a live run.

- **Outcomes:** 23 of 24 verified, 1 rejected (`synthesis_format`, on
  `rag_limitations` input 1, whose other replay verified with 18 claims).
- **The CUBIC test case is back:** the "binary search attributed to CUBIC"
  pitfall appeared in 4 of 4 CUBIC replays, so fixes can be tested against it
  on frozen evidence.
- **An October open question is answered:** the `python_313` live run that was
  rejected (`quote_mismatch`) verified in both replays of the identical
  evidence. That rejection was model variability, not the evidence.
- **Noise on identical input is large:** `rag_basics` input 1 gave 8 claims
  live and 3–4 in replays; `rag_limitations` input 1 gave a rejection and 18
  claims. Per-question claim counts are not a signal by themselves.

## Plan: corroboration by deterministic text matching (option C)

The AI-based version failed (see `corroboration-experiment-findings.md`): the
verifier named corroborating evidence once in 17 claims. Option C counts
supporting sites with plain Python and no AI call: another excerpt from a
different site corroborates a claim when it shares enough of the claim's
content words, including every number in the claim.

### Success criteria, written before measuring

Measured on the 24 baseline replays (frozen evidence, no AI calls):

1. **Catches the known error:** every claim that states the CUBIC "binary
   search" pitfall is labelled 1 site.
2. **Rarely invents agreement:** of claims the matcher labels 2+ sites, at
   least 9 in 10 really have another site stating the same fact, judged by
   reading a sample of at least 20 matches.
3. **Useful:** at least 40% of all verified claims get 2+ sites. (The AI
   version left 88% at 1 site, which warned about nothing.)

If any criterion fails, it is not built into the app.

Limits of this measurement: one rater (not blind), one model, 12 inputs.

### Result (measured 10 Dec 2026, threshold 0.6 fixed in advance)

Matcher: another site's excerpt corroborates a claim when it contains at
least 60% of the claim's content words (stop words removed, light plural
stemming, minimum 3 words) and every number in the claim.

| Criterion | Result |
|---|---|
| 1. Known CUBIC error labelled 1 site | **Met:** 4 of 4 replays |
| 2. At least 9 in 10 matches real | **Met:** 25 of 27 matched pairs read as real agreement (93%); the 2 misses are one repeated pair ("main difference is the window increase function" vs "Reno relies on linear growth") |
| 3. At least 40% of claims get 2+ sites | **Failed:** 22 of 96 verified claims (23%) |

Exploratory threshold sweep on the same data (not a test, since it was run
after seeing the result):

| Threshold | Claims with 2+ sites | Wrong CUBIC claim labelled 2+ sites |
|---|---|---|
| 0.6 | 23% | 0 of 4 |
| 0.5 | 28% | 0 of 4 |
| 0.4 | 33% | 1 of 4 |
| 0.3 | 50% | 2 of 4 |

**Decision:** not built into the app. Word overlap is precise but misses most
paraphrased agreement; loosening it enough to be useful also makes the known
wrong claim look corroborated, which defeats the purpose.

**Lesson:** the hard part of corroboration is semantic ("states the same
fact"), and both cheap routes fail on opposite sides: the AI piggyback
under-reports (recall), word overlap cannot be loosened without false
agreement (precision). A real attempt would need a dedicated model call for
this one task, measured with replays against this baseline. Not pursued now.

**What the replay tool proved on the way:** the whole option-C experiment cost
zero AI calls and ran on frozen evidence that still contains the October
error, which live search could no longer provide.
