"""One report view for both apps: status, question and answer, claims, details.

Used by the local app (app.py) and the public site (public_ui.py), so a report
looks the same wherever it is shown.

Security: everything that came from research - the question, answer, claims,
page titles and excerpts - is rendered with ``st.text`` (no Markdown, no HTML)
or as a button label. Only fixed strings from this module are formatted.
Source links go through ``safe_source_url``, which allows plain http(s) only.
"""
from collections.abc import Callable

import streamlit as st

from research_agent.ui_service import safe_source_url


def status(result) -> tuple[str, str, str]:
    """(label, icon, colour) for the report's trust badge. Fixed values only."""
    summary = getattr(result, 'summary', None)
    if not result.report.citations:
        return 'No verified answer', ':material/block:', 'gray'
    if getattr(summary, 'end_reason', None) == 'sufficient':
        return 'Verified answer', ':material/verified:', 'green'
    # Verified claims, but research stopped early (for example at a budget limit).
    return 'Verified partial answer', ':material/rule:', 'orange'


def facts(result) -> str:
    claims = len(result.report.citations)
    cited = {source.id for citation in result.report.citations
             for source in result.citation_sources(citation)}
    rounds = getattr(result, 'iterations', 0)
    return (f'{claims} verified claim{"s" if claims != 1 else ""} · '
            f'{len(cited)} source{"s" if len(cited) != 1 else ""} cited · '
            f'{rounds} research round{"s" if rounds != 1 else ""}')


def render_status(result) -> None:
    label, icon, colour = status(result)
    left, right = st.columns([1, 3], vertical_alignment='center')
    with left:
        st.badge(label, icon=icon, color=colour)
    right.caption(facts(result))


def render_question_and_answer(result) -> None:
    with st.container(border=True):
        st.caption('Question')
        st.text(result.report.question)
        st.caption('Answer')
        st.text(result.report.content)


def render_claims(result, *, key: str = '') -> None:
    citations = result.report.citations
    if not citations:
        return
    st.markdown('**Claims and their evidence**')
    evidence = {item.id: item for item in result.evidence}
    for index, citation in enumerate(citations, start=1):
        with st.container(border=True):
            st.caption(f'Claim {index}')
            st.text(citation.claim_text)
            for source in result.citation_sources(citation):
                name, link = st.columns([3, 1], vertical_alignment='center')
                name.text(f'{source.title or source.domain}  ·  {source.domain}')
                url = safe_source_url(source)
                if url:
                    link.link_button('Open source', url, key=f'{key}open_{citation.id}_{source.id}',
                                     use_container_width=True)
                else:
                    link.caption('Link unavailable')
            passages = [evidence[eid] for eid in citation.evidence_ids if eid in evidence]
            label = 'Supporting passage' if len(passages) == 1 else 'Supporting passages'
            with st.expander(f'{label} for claim {index}', expanded=False):
                for item in passages:
                    st.text(f'"{item.excerpt}"')


def render_run_summary(result, *, heading: bool = False) -> None:
    """Exact run details, kept secondary to the answer."""
    if heading:
        st.subheader('Run summary')
    summary = getattr(result, 'summary', None)
    if summary is None:
        st.caption('A detailed run summary was not recorded for this older result.')
        a, b, c = st.columns(3)
        a.metric('Research rounds', result.iterations)
        b.metric('Searches', result.searches)
        c.metric('Sources found', len(result.sources))
        return
    st.text(summary.stop_message)
    st.text(summary.outcome_message)
    st.table(summary.rows())
    st.caption('Budget used counts committed reservations, including failed attempts and '
               'reserved final verification calls. These are not provider billing or token totals.')


def render_downloads(result, *, key: str = '') -> None:
    left, right = st.columns(2)
    left.download_button('Download report (.txt)', result.text_export(),
                         file_name='research-report.txt', mime='text/plain',
                         use_container_width=True, key=f'{key}report_download')
    right.download_button('Download evidence (.json)', result.json_export(),
                          file_name='research-evidence.json', mime='application/json',
                          use_container_width=True, key=f'{key}evidence_download')


def render_report(
    result,
    *,
    key: str = '',
    note: str | None = None,
    notes: Callable[[], None] | None = None,
    extra_sources: Callable[[], None] | None = None,
) -> None:
    """The full report. ``notes`` and ``extra_sources`` let an app add its own parts."""
    render_status(result)
    if note:
        st.caption(note)
    if not result.report.citations:
        st.warning('This run did not produce an answer with verified citations.')
    render_question_and_answer(result)
    if notes is not None:
        notes()
    render_claims(result, key=key)
    if extra_sources is not None:
        extra_sources()
    with st.expander('Run details', expanded=False):
        depth = getattr(result, 'depth', None)
        if depth is not None:
            st.caption('This run: ' + depth.summary)
        render_run_summary(result)
    render_downloads(result, key=key)
