"""Shared report view: status badge, summary line and local layout (offline)."""
from dataclasses import replace
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

import research_agent.history as history_module
import research_agent.ui_service as service
from research_agent.results_view import facts, status
from research_agent.run_summary import BudgetCounter, RunSummary
from test_ui import completed

APP = Path(__file__).resolve().parents[1] / 'app.py'


def summary(end_reason):
    counter = BudgetCounter(used=1, limit=2)
    return RunSummary(rounds=counter, searches=counter, sources=counter, page_reads=counter,
                      ai_calls=counter, end_reason=end_reason, outcome='verified')


@pytest.mark.parametrize('end_reason, label, colour', [
    ('sufficient', 'Verified answer', 'green'),
    ('round_limit', 'Verified partial answer', 'orange'),
])
def test_status_for_verified_answers(end_reason, label, colour):
    result = replace(completed(), summary=summary(end_reason))
    assert status(result)[0] == label and status(result)[2] == colour


def test_status_without_citations_never_says_verified():
    result = completed()
    result.report.citations.clear()
    label, _, colour = status(result)
    assert label == 'No verified answer' and colour == 'gray'
    assert facts(result).startswith('0 verified claims · 0 sources cited')


def test_summary_line_counts_claims_sources_and_rounds():
    assert facts(completed()) == '1 verified claim · 1 source cited · 1 research round'


def test_local_report_uses_the_shared_view(monkeypatch, tmp_path):
    store = history_module.HistoryStore(tmp_path / 'history.sqlite')
    monkeypatch.setattr(history_module, 'get_history_store', lambda: store)
    monkeypatch.setenv('RESEARCH_AGENT_LOCAL', '1')
    monkeypatch.setattr(service, 'run_question', lambda *a, **k: completed('A question'))
    app = AppTest.from_file(APP, default_timeout=10).run()
    app.text_area[0].set_value('A question')
    app.button[0].click().run()
    assert not app.exception
    assert any(t.value == 'Supported answer.' for t in app.text)
    assert any(c.value == 'Claim 1' for c in app.caption)
    assert [b.label for b in app.get('link_button') if b.label == 'Open source'] == ['Open source']
    assert {b.label for b in app.get('download_button')} == {'Download report (.txt)',
                                                           'Download evidence (.json)'}


def test_developer_tools_live_in_the_sidebar(monkeypatch, tmp_path):
    store = history_module.HistoryStore(tmp_path / 'history.sqlite')
    monkeypatch.setattr(history_module, 'get_history_store', lambda: store)
    monkeypatch.setenv('RESEARCH_AGENT_LOCAL', '1')
    app = AppTest.from_file(APP, default_timeout=10).run()
    assert not app.exception
    assert 'Developer tools' in [e.label for e in app.sidebar.expander]
    assert 'Developer tools' not in [e.label for e in app.main.expander]
