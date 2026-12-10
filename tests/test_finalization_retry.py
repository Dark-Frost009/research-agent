"""One funded retry after a draft fails a deterministic check.

Rule under test (see finalization_orchestration.route_after_finalization):

- a draft rejected by a Python check (quote_mismatch, synthesis_format) is
  drafted once more, with a newly authorized synthesis + verifier pair;
- semantic-verifier rejections are never retried;
- never more than one retry, and never without budget for a full pair;
- nothing from the failed draft survives or reaches the second prompt.
"""

from __future__ import annotations

import pytest

from research_agent.graph.builder import build_research_graph
from research_agent.graph.nodes.finalization_orchestration import (
    MAX_FINALIZATION_ATTEMPTS,
    route_after_finalization,
)
from research_agent.graph.nodes.synthesis import (
    ClaimEvidenceSupport,
    SynthesisResponse,
    SynthesizedClaim,
    Synthesizer,
)
from research_agent.graph.nodes.synthesis_verifier import (
    ClaimSupportVerdict,
    SynthesisVerificationResponse,
)
from research_agent.models.schemas import CritiqueResult
from research_agent.run_summary import RunSummary, summarize_run

import test_finalization_orchestration as fin
from test_production_graph import (
    GraphCritic,
    GraphEvidenceExtractor,
    GraphPlanner,
    GraphSearchNode,
    GraphSourceFetcher,
    _context,
    _initial_state,
    _initial_sub_question,
    _policy,
)

GOOD = "Evidence sentence 1."
FAILED_DRAFT = "FAILED DRAFT MARKER"


def _bad_quote() -> SynthesisResponse:
    return SynthesisResponse(
        content=f"{FAILED_DRAFT}: {GOOD}",
        claims=[SynthesizedClaim(
            claim_text=GOOD,
            evidence_support=[ClaimEvidenceSupport(
                evidence_handle="E1",
                supporting_quote="A quote that is not in the excerpt.",
            )],
        )],
    )


def _unknown_handle() -> SynthesisResponse:
    return SynthesisResponse(
        content=f"{FAILED_DRAFT}: {GOOD}",
        claims=[SynthesizedClaim(
            claim_text=GOOD,
            evidence_support=[ClaimEvidenceSupport(
                evidence_handle="E99", supporting_quote=GOOD,
            )],
        )],
    )


def _good() -> SynthesisResponse:
    return SynthesisResponse(
        content=GOOD,
        claims=[SynthesizedClaim(
            claim_text=GOOD,
            evidence_support=[ClaimEvidenceSupport(
                evidence_handle="E1", supporting_quote=GOOD,
            )],
        )],
    )


def _verdict(supported: bool) -> SynthesisVerificationResponse:
    return SynthesisVerificationResponse(
        coverage_complete=True,
        claim_verdicts=[ClaimSupportVerdict(
            claim_handle="C1", supported=supported,
            reason=None if supported else "Not supported.",
        )],
    )


class ScriptedLLM:
    """Returns the scripted drafts in order; records every request."""

    def __init__(self, drafts, *, verifier_supports: bool = True) -> None:
        self.drafts = list(drafts)
        self.verifier_supports = verifier_supports
        self.calls: list[type] = []
        self.synthesis_prompts: list[tuple[str, str]] = []

    def generate_structured(self, *, system_prompt, user_prompt, response_model):
        self.calls.append(response_model)
        if response_model is SynthesisResponse:
            self.synthesis_prompts.append((system_prompt, user_prompt))
            return self.drafts.pop(0)
        assert response_model is SynthesisVerificationResponse
        return _verdict(self.verifier_supports)


def _run(llm: ScriptedLLM, *, max_llm_calls_per_run: int = 10) -> dict:
    context = _context(
        planner=GraphPlanner(planned=[_initial_sub_question()]),
        search_node=GraphSearchNode(),
        source_fetcher=GraphSourceFetcher(),
        evidence_extractor=GraphEvidenceExtractor(),
        critic=GraphCritic(outcomes=[CritiqueResult(
            sufficient=True, gaps=[], follow_up_questions=[],
        )]),
        synthesizer=Synthesizer(llm=llm),
        budget_policy=_policy(max_llm_calls_per_run=max_llm_calls_per_run),
    )
    return build_research_graph().invoke(_initial_state(), context=context)


# ---------------------------------------------------------------------------
# Whole graph, real Synthesizer
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("first,reason", [
    (_bad_quote, "quote_mismatch"),
    (_unknown_handle, "synthesis_format"),
])
def test_failed_draft_is_drafted_once_more_and_can_be_verified(first, reason):
    llm = ScriptedLLM([first(), _good()])
    result = _run(llm)

    assert llm.calls == [SynthesisResponse, SynthesisResponse, SynthesisVerificationResponse]
    assert result["finalization_outcome"] == "verified"
    assert result["finalization_rejection_reason"] is None
    assert result["finalization_retry_reason"] == reason
    assert result["finalization_attempts"] == 2
    # 3 research calls + 2 reserved per attempt (the unused verifier slot of
    # the failed attempt is not refunded).
    assert result["llm_calls_used"] == 7
    report = result["final_report"]
    assert report.content == GOOD
    assert [c.claim_text for c in report.citations] == [GOOD]
    assert FAILED_DRAFT not in repr(result)


def test_second_prompt_is_identical_and_carries_no_failed_draft_text():
    llm = ScriptedLLM([_bad_quote(), _good()])
    _run(llm)

    first, second = llm.synthesis_prompts
    assert first == second
    assert FAILED_DRAFT not in second[0] + second[1]


def test_at_most_one_retry_then_the_rejection_stands():
    llm = ScriptedLLM([_bad_quote(), _unknown_handle()])
    result = _run(llm)

    assert llm.calls == [SynthesisResponse, SynthesisResponse]
    assert result["finalization_outcome"] == "verification_rejected"
    # The reason shown is the final attempt's; the first is kept separately.
    assert result["finalization_rejection_reason"] == "synthesis_format"
    assert result["finalization_retry_reason"] == "quote_mismatch"
    assert result["final_report"].citations == []
    assert FAILED_DRAFT not in repr(result)


def test_verifier_rejection_is_never_retried():
    llm = ScriptedLLM([_good(), _good()], verifier_supports=False)
    result = _run(llm)

    assert llm.calls == [SynthesisResponse, SynthesisVerificationResponse]
    assert result["finalization_rejection_reason"] == "unsupported_claim"
    assert result["finalization_attempts"] == 1
    assert "finalization_retry_reason" not in result


def test_no_retry_without_budget_for_a_full_pair():
    # 3 research calls + 2 for the first attempt leaves 1 of 6: not enough.
    llm = ScriptedLLM([_bad_quote(), _good()])
    result = _run(llm, max_llm_calls_per_run=6)

    assert llm.calls == [SynthesisResponse]
    assert result["finalization_outcome"] == "verification_rejected"
    assert result["finalization_rejection_reason"] == "quote_mismatch"
    assert result["llm_calls_used"] == 5


def test_first_draft_success_makes_no_retry():
    llm = ScriptedLLM([_good()])
    result = _run(llm)

    assert llm.calls == [SynthesisResponse, SynthesisVerificationResponse]
    assert result["finalization_attempts"] == 1
    assert "finalization_retry_reason" not in result
    assert result["llm_calls_used"] == 5


# ---------------------------------------------------------------------------
# Router decisions, one condition at a time
# ---------------------------------------------------------------------------


def _routed(*, outcome="verification_rejected", reason="quote_mismatch",
            attempts=1, llm_calls_used=2, max_llm_calls_per_run=20):
    state = fin._state(llm_calls_used=llm_calls_used)
    state.update(finalization_outcome=outcome,
                 finalization_rejection_reason=reason,
                 finalization_attempts=attempts)
    before = dict(state)
    context = fin._context(budget_policy=fin._policy(
        max_llm_calls_per_run=max_llm_calls_per_run))
    route = route_after_finalization(state, fin._runtime(context))
    assert state == before  # routing never changes state or spends budget
    return route


@pytest.mark.parametrize("reason", ["quote_mismatch", "synthesis_format"])
def test_router_retries_deterministic_failures(reason):
    assert _routed(reason=reason) == "retry_finalization"


@pytest.mark.parametrize("reason", ["verifier_format", "unsupported_claim", "incomplete_coverage"])
def test_router_never_retries_verifier_decisions(reason):
    assert _routed(reason=reason) == "assemble_final_report"


@pytest.mark.parametrize("outcome", ["verified", "no_evidence", "finalization_budget", "no_verified_answer"])
def test_router_ignores_outcomes_that_are_not_rejections(outcome):
    assert _routed(outcome=outcome, reason=None) == "assemble_final_report"


def test_router_stops_at_the_attempt_limit():
    assert MAX_FINALIZATION_ATTEMPTS == 2
    assert _routed(attempts=2) == "assemble_final_report"


@pytest.mark.parametrize("used,expected", [
    (18, "retry_finalization"),     # exactly 2 left
    (19, "assemble_final_report"),  # 1 left: a half-funded retry never runs
])
def test_router_requires_a_fully_funded_pair(used, expected):
    assert _routed(llm_calls_used=used) == expected


# ---------------------------------------------------------------------------
# Summary wording
# ---------------------------------------------------------------------------


def _summary(**changes) -> RunSummary:
    counter = {"used": 1, "limit": 2}
    values = dict(rounds=counter, searches=counter, sources=counter,
                  page_reads=counter, ai_calls=counter, end_reason="sufficient",
                  outcome="verified")
    values.update(changes)
    return RunSummary.model_validate(values)


def test_summary_says_when_the_answer_was_drafted_twice():
    message = _summary(retry_reason="quote_mismatch").outcome_message
    assert "drafted once more" in message
    assert "word for word" in message
    assert "drafted once more" not in _summary().outcome_message


def test_partial_answers_also_mention_the_redraft():
    # A verified answer from a run that still wanted more research has its own
    # first sentence; the redraft note must not be dropped after it.
    message = _summary(end_reason="round_limit",
                       retry_reason="synthesis_format").outcome_message
    assert message.startswith("A partial answer with verified citations")
    assert "drafted once more" in message


def test_older_summaries_without_the_field_still_load():
    assert _summary().retry_reason is None


def test_summarize_run_copies_the_retry_reason():
    state = fin._state(llm_calls_used=4)
    state.update(finalization_outcome="verified",
                 finalization_rejection_reason=None,
                 finalization_retry_reason="synthesis_format",
                 research_stop_reason="sufficient")
    summary = summarize_run(state, fin._policy().limits)
    assert summary.retry_reason == "synthesis_format"
    assert summary.rejection_reason is None
