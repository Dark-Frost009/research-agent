"""Public page layout: header, key points, sections and footer (offline)."""
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

import research_agent.public_access as access
import research_agent.ui_theme as theme

APP = Path(__file__).resolve().parents[1] / 'public_app.py'


def page_text(app):
    return ' '.join(item.value for item in app.markdown)


@pytest.fixture
def demo_only(monkeypatch, tmp_path):
    for name in ('PUBLIC_ENABLED', 'PUBLIC_AUTH_PREVIEW', 'PUBLIC_LIVE_ENABLED'):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv('PUBLIC_USAGE_DB', str(tmp_path / 'usage.db'))


def test_demo_page_explains_the_project_before_the_sample(demo_only):
    app = AppTest.from_file(APP).run()
    assert not app.exception
    text = page_text(app)
    for expected in ('Portfolio project', 'Research Agent', 'Sample report',
                     'Built by Sayantan Chaklader'):
        assert expected in text
    assert text.index('Research Agent') < text.index('Sample report')
    assert 'Try it live' not in text  # live research is not configured here
    assert not app.info  # the old banners are gone
    # The key-point boxes and header buttons were removed at the owner's request.
    assert 'Checked citations' not in text
    assert not [b for b in app.get('link_button') if b.label in {'View the code', 'Read the evaluation'}]


def test_footer_links_point_to_the_owner():
    assert theme.REPO_URL == 'https://github.com/Dark-Frost009/research-agent'
    assert theme.LINKEDIN_URL.startswith('https://www.linkedin.com/in/')


def test_live_section_sits_between_the_header_and_the_sample(demo_only, monkeypatch):
    for name, value in dict(ENABLED='true', PASSWORD_HASH=access.hash_password('test-only-passphrase-7'),
                            GEMINI_API_KEY='g', TAVILY_API_KEY='t', GEMINI_MODEL='m').items():
        monkeypatch.setenv(f'PUBLIC_LIVE_{name}', value)
    app = AppTest.from_file(APP).run()
    assert not app.exception
    text = page_text(app)
    assert text.index('Research Agent') < text.index('Try it live') < text.index('Sample report')
    assert [item.key for item in app.text_input] == ['live_password_input']


def test_html_helpers_take_no_research_content():
    # Research content must never reach unsafe_allow_html: the header and
    # footer take no arguments, and section titles come from this codebase.
    import inspect
    assert not inspect.signature(theme.render_public_hero).parameters
    assert not inspect.signature(theme.render_footer).parameters
