"""Replaying the final step on frozen evidence: offline, AI faked.

The real finalization nodes and the real Synthesizer/verifier run; only the
LLM is scripted. No network, no keys.
"""
import json
from dataclasses import replace
from datetime import datetime, timezone

import pytest

import research_agent.replay as replay
from research_agent.graph.nodes.synthesis import SynthesisResponse, Synthesizer
from research_agent.graph.nodes.synthesis_verifier import (
    ClaimSupportVerdict,
    SynthesisVerificationResponse,
)
from research_agent.live_compare import load_batch, _warnings
from research_agent.live_metrics import check_expectations, compute_run_metrics, Expectations
from research_agent.live_questions import load_questions
from research_agent.live_runner import DEFAULT_QUESTIONS, RunRecord
from research_agent.llm.client import LLMRateLimitError
from research_agent.models.schemas import Citation, Evidence, ResearchReport, Source
from research_agent.run_summary import BudgetCounter, RunSummary
from test_production_graph import _isolated_context

EXCERPT = 'CUBIC grows the congestion window as a cubic function of time.'
QUESTION = 'How does the CUBIC congestion control algorithm in TCP differ from Reno?'


# --- A saved live run, as the live runner writes it ------------------------

def saved_export(excerpt=EXCERPT, *, evidence=True):
    items = [Evidence(id='ev_1', source_id='src_1', excerpt=excerpt)] if evidence else []
    summary = RunSummary(
        rounds=BudgetCounter(used=1, limit=2), searches=BudgetCounter(used=4, limit=8),
        sources=BudgetCounter(used=3, limit=12), page_reads=BudgetCounter(used=3, limit=12),
        ai_calls=BudgetCounter(used=11, limit=64), end_reason='sufficient',
        outcome='verified')
    return {
        'report': ResearchReport(question=QUESTION, content='Old answer.', citations=[]).model_dump(mode='json'),
        'evidence': [e.model_dump(mode='json') for e in items],
        'sources': [Source(id='src_1', url='https://blog.example/cubic', domain='blog.example').model_dump(mode='json')],
        'iterations': 1, 'searches': 4, 'issues': [], 'depth': None, 'summary': summary.model_dump(),
    }


def save_run(directory, name, *, status='completed', run_index=1, **export_kwargs):
    export = saved_export(**export_kwargs)
    completed = status == 'completed'
    record = RunRecord(
        label=directory.name, question_id='cubic_vs_reno', run_index=run_index,
        started_at=datetime(2026, 10, 24, tzinfo=timezone.utc), elapsed_seconds=40.0,
        depth='Standard', status=status, export=export,
        interruption_reason=None if completed else 'quota',
        metrics=compute_run_metrics(export) if completed else None,
        expectations=check_expectations(export, Expectations()) if completed else None)
    directory.mkdir(parents=True, exist_ok=True)
    (directory / name).write_text(record.model_dump_json(), encoding='utf-8')


# --- A real context whose only fake part is the LLM ------------------------

class ScriptedLLM:
    def __init__(self, quote=EXCERPT, *, fail=None):
        self.quote, self.fail, self.calls = quote, fail, 0

    def generate_structured(self, *, system_prompt, user_prompt, response_model):
        self.calls += 1
        if self.fail:
            raise self.fail
        if response_model is SynthesisResponse:
            return SynthesisResponse(content=EXCERPT, claims=[{
                'claim_text': EXCERPT,
                'evidence_support': [{'evidence_handle': 'E1', 'supporting_quote': self.quote}]}])
        return SynthesisVerificationResponse(coverage_complete=True, claim_verdicts=[
            ClaimSupportVerdict(claim_handle='C1', supported=True)])

    def generate_text(self, **_):
        raise AssertionError('not used')


class Application:
    def __init__(self, llm):
        self.context = replace(_isolated_context(), synthesizer=Synthesizer(llm=llm))


@pytest.fixture
def source_dir(tmp_path):
    batch = tmp_path / 'live-evals' / 'reasons'
    save_run(batch, 'cubic_vs_reno__1.json')
    save_run(batch, 'cubic_vs_reno__2.json', run_index=2, excerpt=EXCERPT + ' It replaced BIC.')
    save_run(batch, 'cubic_vs_reno__3.json', run_index=3, status='interrupted')
    save_run(batch, 'cubic_vs_reno__4.json', run_index=4, evidence=False)
    save_run(batch, 'cubic_vs_reno__5.limited.json', run_index=5)
    return batch


def test_only_completed_runs_with_evidence_are_inputs(source_dir):
    inputs = replay.load_replay_inputs(source_dir)
    assert [i.source_file for i in inputs] == ['reasons/cubic_vs_reno__1.json', 'reasons/cubic_vs_reno__2.json']
    assert inputs[0].question == QUESTION and inputs[0].iterations == 1 and inputs[0].depth == 'Standard'
    assert replay.load_replay_inputs(source_dir, {'rag_basics'}) == []


def test_fingerprint_identifies_the_exact_input(source_dir):
    first, second = replay.load_replay_inputs(source_dir)
    assert first.fingerprint != second.fingerprint
    again = replay.load_replay_inputs(source_dir)[0]
    assert again.fingerprint == first.fingerprint and len(first.fingerprint) == 12
    assert first.replay_of == f'reasons/cubic_vs_reno__1.json#{first.fingerprint}'


class FirstQuoteWrongLLM(ScriptedLLM):
    """The first draft misquotes its evidence; the second is correct."""

    def generate_structured(self, *, system_prompt, user_prompt, response_model):
        self.quote = 'A quote that is not in the excerpt.' if self.calls == 0 else EXCERPT
        return super().generate_structured(system_prompt=system_prompt, user_prompt=user_prompt,
                                           response_model=response_model)


def test_replay_applies_the_same_single_retry_as_the_graph(source_dir):
    item = replay.load_replay_inputs(source_dir)[0]
    llm = FirstQuoteWrongLLM()
    result = replay.replay_final_step(item, Application(llm))
    assert llm.calls == 3  # failed draft, second draft, verification
    summary = result.summary
    assert summary.outcome == 'verified' and summary.rejection_reason is None
    assert summary.retry_reason == 'quote_mismatch'
    assert (summary.ai_calls.used, summary.ai_calls.limit) == (4, 4)


def test_resolve_source_by_label_or_path(source_dir):
    live_dir = source_dir.parent
    assert replay.resolve_source_dir('reasons', live_dir) == source_dir
    assert replay.resolve_source_dir(str(source_dir), live_dir) == source_dir
    with pytest.raises(replay.ReplayError):
        replay.resolve_source_dir('missing', live_dir)


def test_replay_runs_the_real_final_step_on_frozen_evidence(source_dir):
    item = replay.load_replay_inputs(source_dir)[0]
    llm = ScriptedLLM()
    result = replay.replay_final_step(item, Application(llm))
    assert llm.calls == 2  # synthesis + verification, nothing else
    assert result.report.question == QUESTION
    assert [c.evidence_ids for c in result.report.citations] == [['ev_1']]
    summary = result.summary
    assert summary.outcome == 'verified' and summary.rejection_reason is None
    assert (summary.ai_calls.used, summary.ai_calls.limit) == (2, 4)
    assert summary.retry_reason is None
    # Research counters describe the frozen input and are copied unchanged.
    assert (summary.searches.used, summary.page_reads.used, summary.end_reason) == (4, 3, 'sufficient')
    assert result.evidence == item.evidence and result.sources == item.sources


def test_a_rejected_answer_is_recorded_like_a_live_rejection(source_dir):
    item = replay.load_replay_inputs(source_dir)[0]
    result = replay.replay_final_step(item, Application(ScriptedLLM(quote='Words not in the excerpt.')))
    assert result.summary.outcome == 'verification_rejected'
    assert result.summary.rejection_reason == 'quote_mismatch'
    assert result.report.citations == []


def run(plan, llm_factory, *, max_runs=10, log=None, sleeps=None):
    built = []

    def build(depth):
        built.append(depth)
        return Application(llm_factory())

    result = replay.run_replays(
        plan, label='replay-test', questions={q.id: q for q in load_questions(DEFAULT_QUESTIONS).questions},
        build_application=build, models=('gemini', 'worker-m', 'final-m'), commit='abc123',
        max_runs=max_runs, pause_seconds=7,
        log=(log if log is not None else []).append, sleep=(sleeps if sleeps is not None else []).append)
    return result, built


def test_batch_saves_scored_replay_records_and_resumes(source_dir, tmp_path):
    out = tmp_path / 'replays' / 'replay-test'
    plan = replay.plan_replays(replay.load_replay_inputs(source_dir), 2, out)
    assert [p.path.name for p in plan] == ['cubic_vs_reno__src1__1.json', 'cubic_vs_reno__src2__1.json',
                                           'cubic_vs_reno__src1__2.json', 'cubic_vs_reno__src2__2.json']
    sleeps = []
    result, built = run(plan, ScriptedLLM, max_runs=3, sleeps=sleeps)
    assert (result.finished, result.skipped, result.stopped) == (3, 0, None)
    assert built == ['Standard'] * 3 and sleeps == [7, 7]
    record = RunRecord.model_validate_json((out / 'cubic_vs_reno__src1__1.json').read_text())
    assert record.mode == 'replay' and record.replay_of.startswith('reasons/cubic_vs_reno__1.json#')
    assert record.metrics.claims == 1 and record.expectations is not None
    assert (record.worker_model, record.git_commit) == ('worker-m', 'abc123')
    again, _ = run(replay.plan_replays(replay.load_replay_inputs(source_dir), 2, out), ScriptedLLM)
    assert (again.finished, again.skipped) == (1, 3)


@pytest.mark.parametrize('error, stopped', [(LLMRateLimitError('429 limit'), 'provider'),
                                            (RuntimeError('secret detail'), 'error')])
def test_failures_stop_the_batch_and_save_nothing(source_dir, tmp_path, error, stopped):
    out = tmp_path / 'replays' / 'x'
    log = []
    result, _ = run(replay.plan_replays(replay.load_replay_inputs(source_dir), 1, out),
                    lambda: ScriptedLLM(fail=error), log=log)
    assert result.stopped == stopped and result.finished == 0
    assert not out.exists() or not list(out.glob('*.json'))
    assert 'secret detail' not in ' '.join(log) and '429 limit' not in ' '.join(log)


def test_dry_run_makes_no_ai_request(source_dir, tmp_path):
    log = []

    def factory():
        raise AssertionError('dry run must not build providers')

    code = replay.main(['--from', 'reasons', '--label', 'replay-dry', '--live-dir', str(source_dir.parent),
                        '--out-dir', str(tmp_path / 'replays'), '--runs', '2', '--dry-run'],
                       log=log.append, application_factory=factory)
    text = '\n'.join(log)
    assert code == 0
    assert 'Replaying 2 saved run(s)' in text and 'at most 16 AI calls, no searches' in text
    assert 'Dry run: no AI request was made.' in text
    assert not (tmp_path / 'replays').exists()


def test_main_runs_end_to_end_with_an_injected_factory(source_dir, tmp_path):
    code = replay.main(['--from', str(source_dir), '--label', 'replay-e2e', '--out-dir', str(tmp_path / 'r'),
                        '--pause-seconds', '0'], log=[].append,
                       application_factory=lambda: (lambda depth: Application(ScriptedLLM()), ('g', 'w', 'f')))
    assert code == 0 and len(list((tmp_path / 'r' / 'replay-e2e').glob('*.json'))) == 2


def test_record_marks_replays_consistently():
    base = dict(label='x', question_id='q', run_index=1, started_at=datetime.now(timezone.utc),
                elapsed_seconds=1.0, depth='Standard', status='interrupted', export={},
                interruption_reason='quota')
    assert RunRecord(**base).mode == 'live'
    with pytest.raises(ValueError):
        RunRecord(**base, mode='replay')
    with pytest.raises(ValueError):
        RunRecord(**base, replay_of='a#b')


def test_compare_warns_about_live_versus_replay_and_different_inputs(source_dir, tmp_path):
    out_a, out_b = tmp_path / 'r' / 'a', tmp_path / 'r' / 'b'
    inputs = replay.load_replay_inputs(source_dir)
    run(replay.plan_replays(inputs, 1, out_a), ScriptedLLM)
    run(replay.plan_replays(inputs[:1], 1, out_b), ScriptedLLM)
    live = load_batch(source_dir)
    a, b = load_batch(out_a), load_batch(out_b)
    assert any('One batch is live' in w for w in _warnings(live, a))
    assert any('different saved inputs' in w for w in _warnings(a, b))
    assert not any('different saved inputs' in w for w in _warnings(a, load_batch(out_a)))
