"""Presentation helpers for the public site: header, key points and footer.

Colours, corners and borders come from ``.streamlit/config.toml``, which both
apps share. This module only adds a few layout styles that config cannot.

Security: ``unsafe_allow_html`` is used ONLY with the fixed strings defined in
this module. Research content (questions, answers, page titles, excerpts) is
never passed here; it is rendered elsewhere as plain text.
"""
import streamlit as st

REPO_URL = 'https://github.com/Dark-Frost009/research-agent'
EVALUATION_URL = REPO_URL + '/blob/main/docs/EVALUATION.md'
LINKEDIN_URL = 'https://www.linkedin.com/in/sayantan-chaklader-06933127a'

_CSS = """
<style>
.block-container { max-width: 880px; padding-top: 2.5rem; }
.ra-eyebrow { font-size: 0.78rem; font-weight: 600; letter-spacing: 0.08em;
  text-transform: uppercase; color: #0F766E; margin-bottom: 0.35rem; }
.ra-title { font-size: 2.6rem; font-weight: 750; line-height: 1.1; margin: 0 0 0.6rem 0; }
.ra-subtitle { font-size: 1.15rem; color: #475569; line-height: 1.5; margin-bottom: 1.1rem; }
.ra-point { border: 1px solid #E2E8F0; border-radius: 0.6rem; padding: 0.9rem 1rem;
  height: 100%; background: #FFFFFF; }
.ra-point-title { font-weight: 650; margin-bottom: 0.25rem; }
.ra-point-text { font-size: 0.92rem; color: #475569; line-height: 1.45; }
.ra-section { font-size: 1.35rem; font-weight: 650; margin: 1.6rem 0 0.2rem 0; }
.ra-section-note { color: #64748B; font-size: 0.93rem; margin-bottom: 0.6rem; }
.ra-footer { color: #64748B; font-size: 0.85rem; text-align: center;
  margin-top: 2.5rem; padding-top: 1rem; border-top: 1px solid #E2E8F0; }
.ra-footer a { color: #0F766E; text-decoration: none; }
</style>
"""

POINTS = (
    ('Checked citations',
     'Every quote must appear word for word in its source, and a second AI pass '
     'checks that it supports the claim.'),
    ('Fails closed',
     'If any check fails, the answer is withheld instead of being shown with '
     'confident citations.'),
    ('Safe and bounded',
     'Each run has fixed limits on searches and AI calls, and web pages are '
     'treated as untrusted data.'),
)


def apply_public_styles() -> None:
    st.markdown(_CSS, unsafe_allow_html=True)


def render_public_hero() -> None:
    st.markdown('<div class="ra-eyebrow">Portfolio project · Sayantan Chaklader</div>'
                '<div class="ra-title">Research Agent</div>'
                '<div class="ra-subtitle">Answers questions from the live web and cites '
                'only what it can verify.</div>', unsafe_allow_html=True)
    left, right, _ = st.columns([1, 1, 2])
    left.link_button('View the code', REPO_URL, use_container_width=True)
    right.link_button('Read the evaluation', EVALUATION_URL, use_container_width=True)


def render_key_points() -> None:
    for column, (title, text) in zip(st.columns(len(POINTS)), POINTS):
        column.markdown(f'<div class="ra-point"><div class="ra-point-title">{title}</div>'
                        f'<div class="ra-point-text">{text}</div></div>', unsafe_allow_html=True)


def render_section(title: str, note: str = '') -> None:
    """A section heading. Only call with fixed strings from this codebase."""
    html = f'<div class="ra-section">{title}</div>'
    if note:
        html += f'<div class="ra-section-note">{note}</div>'
    st.markdown(html, unsafe_allow_html=True)


def render_footer() -> None:
    st.markdown(f'<div class="ra-footer">Built by Sayantan Chaklader · '
                f'<a href="{REPO_URL}" target="_blank">GitHub</a> · '
                f'<a href="{LINKEDIN_URL}" target="_blank">LinkedIn</a></div>',
                unsafe_allow_html=True)
