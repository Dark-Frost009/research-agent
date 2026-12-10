"""The "Supported by N sites" label in results, exports, apps and metrics."""
import json
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

import research_agent.public_access as access
import research_agent.public_service as public
import research_agent.ui_service as service
from research_agent.live_compare import _share_one_site
from research_agent.live_metrics import Expectations, check_expectations, compute_run_metrics
from research_agent.models.schemas import Citation, Evidence, ResearchReport, Source

ROOT = Path(__file__).resolve().parents[1]


def result():
    """Claim 1: one site (blog, twice). Claim 2: blog plus Wikipedia."""
    return service.CompletedResearch(
        report=ResearchReport(
            question='How does CUBIC differ from Reno?',
            content='CUBIC uses a binary search increase. Its window is a cubic function of time.',
            citations=[
                Citation(id='c1', claim_text='CUBIC uses a binary search increase.',
                         evidence_ids=['e_blog1'], corroborated_by=['e_blog2']),
                Citation(id='c2', claim_text='Its window is a cubic function of time.',
                         evidence_ids=['e_blog2'], corroborated_by=['e_wiki']),
            ]),
        evidence=[Evidence(id='e_blog1', source_id='s_blog', excerpt='Binary search increase.'),
                  Evidence(id='e_blog2', source_id='s_blog', excerpt='A cubic function of time.'),
                  Evidence(id='e_wiki', source_id='s_wiki', excerpt='The window is a cubic function of time.')],
        sources=[Source(id='s_blog', url='https://witestlab.poly.edu/a', domain='witestlab.poly.edu', title='Blog'),
                 Source(id='s_wiki', url='https://en.wikipedia.org/wiki/CUBIC', domain='en.wikipedia.org',
                        title='Wikipedia')],
        iterations=1, searches=2, warning_count=0,
    )


def test_result_labels_and_counts():
    research = result()
    first, second = research.report.citations
    assert research.support_label(first) == 'Supported by 1 site'
    assert research.support_label(second) == 'Supported by 2 sites'
    assert research.single_site_count == 1


def test_text_export_shows_each_label_under_its_claim():
    lines = result().text_export().splitlines()
    first = lines.index('[1] CUBIC uses a binary search increase.')
    second = lines.index('[2] Its window is a cubic function of time.')
    assert lines[first + 1] == '  Supported by 1 site'
    assert lines[second + 1] == '  Supported by 2 sites'


def test_json_export_keeps_corroborating_evidence_ids():
    exported = json.loads(result().json_export())
    assert exported['report']['citations'][1]['corroborated_by'] == ['e_wiki']


def exported():
    export = json.loads(result().json_export())
    export['summary'] = {'outcome': 'verified'}  # live runs always carry a run summary
    return export


def test_live_metrics_and_wrong_claim_site_counts():
    export = exported()
    metrics = compute_run_metrics(export)
    assert (metrics.single_site_claims, metrics.single_site_ratio, metrics.mean_sites_per_claim) == (1, 0.5, 1.5)
    expected = check_expectations(export, Expectations.model_validate({
        'must_mention': [], 'pitfalls': [{'name': 'bic-as-cubic', 'pattern': 'binary search',
                                          'unless': r'\bBIC\b'}]}))
    assert expected.pitfalls_flagged == ['bic-as-cubic']
    assert expected.pitfall_claim_sites == {'bic-as-cubic': [1]}
    assert _share_one_site(expected.pitfall_claim_sites) == 1.0
    assert _share_one_site({}) is None


def test_metrics_for_exports_saved_before_corroboration():
    export = exported()
    for citation in export['report']['citations']:
        del citation['corroborated_by']
    metrics = compute_run_metrics(export)
    assert metrics.single_site_claims == 2 and metrics.mean_sites_per_claim == 1.0


@pytest.fixture
def unlocked_public_app(monkeypatch, tmp_path):
    for name in ('PUBLIC_ENABLED', 'PUBLIC_AUTH_PREVIEW'):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv('PUBLIC_USAGE_DB', str(tmp_path / 'usage.db'))
    for name, value in dict(ENABLED='true', PASSWORD_HASH=access.hash_password('test-only-passphrase-7'),
                            GEMINI_API_KEY='g', TAVILY_API_KEY='t', GEMINI_MODEL='m').items():
        monkeypatch.setenv(f'PUBLIC_LIVE_{name}', value)
    monkeypatch.setattr(public, 'run_live_question', lambda q, p, **k: result())
    app = AppTest.from_file(ROOT / 'public_app.py').run()
    app.text_input(key='live_password_input').set_value('test-only-passphrase-7')
    next(b for b in app.button if b.label == 'Unlock live research').click().run()
    app.text_area(key='live_question').set_value('How does CUBIC differ from Reno?')
    next(b for b in app.button if b.label == 'Start live research').click().run()
    return app


def test_public_app_shows_labels_and_a_neutral_summary(unlocked_public_app):
    app = unlocked_public_app
    assert not app.exception
    captions = [item.value for item in app.caption]
    assert 'Supported by 1 site' in captions and 'Supported by 2 sites' in captions
    notes = [item.value for item in app.info]
    assert any(note.startswith('1 of 2 claims are supported by only one website') for note in notes)
