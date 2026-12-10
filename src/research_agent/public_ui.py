"""Streamlit pieces shared by the hosted entry point.

- render_outcome: the report/partial-evidence display used by both hosted modes,
  built on the shared results_view. Untrusted research text is plain text only.
- render_live_research: the password-gated section shown above the offline demo.

Unlock state lives only in this browser session's server-side state and is tied
to the current password hash: after the operator changes the password, every
open session is locked again on its next interaction.
"""
import hashlib

import streamlit as st

import research_agent.public_service as public
from research_agent.results_view import render_report
from research_agent.incomplete import ResearchInterrupted
from research_agent.public_access import LoginLockedError, LoginUnavailableError, check_password
from research_agent.public_execution import ResearchTimeoutError
from research_agent.public_limits import AdmissionError


def render_outcome(partial, result, *, key: str = '') -> None:
    if partial is not None:
        st.warning(partial.stop_message)
        st.download_button('Download incomplete evidence', partial.json_export(),
                           file_name='incomplete-evidence.json', mime='application/json',
                           key=f'{key}partial_download')
    if result is None:
        return
    st.subheader('Research report')

    def notes():
        for issue in result.issues:
            st.warning(issue)

    render_report(result, key=key, notes=notes)


def _fingerprint(stored_hash: str) -> str:
    return hashlib.sha256(stored_hash.encode('utf-8')).hexdigest()


def clear_live_session() -> None:
    for name in [name for name in st.session_state if str(name).startswith('live_')]:
        del st.session_state[name]


def _render_unlock(stored_hash: str, usage_db) -> None:
    with st.form('live_access', clear_on_submit=True, border=False):
        st.text_input('Password', type='password', key='live_password_input', max_chars=256)
        submitted = st.form_submit_button('Unlock live research', type='primary')
    if not submitted:
        return
    password = st.session_state.get('live_password_input') or ''
    try:
        accepted = check_password(usage_db, password, stored_hash)
    except LoginLockedError as exc:
        st.warning(str(exc))
        return
    except LoginUnavailableError as exc:
        st.error(str(exc))
        return
    if not accepted:
        st.warning('Incorrect password.')
        return
    st.session_state['live_unlocked_for'] = _fingerprint(stored_hash)
    st.rerun()


def _render_research(live) -> None:
    st.success('Live research is unlocked in this browser tab.')
    with st.form('live_research', border=False):
        st.text_area('Research question', key='live_question', max_chars=2000,
                     placeholder='For example: How does TCP CUBIC differ from Reno?')
        start = st.form_submit_button('Start live research', type='primary')
    st.caption('Questions and source pages are sent to Gemini and Tavily, so do not enter '
               'confidential information. Nothing is saved on this server. '
               f'Each run: 1 research round, 2 searches, 4 sources, 12 AI calls, up to three '
               f'minutes. Shared by everyone with the password: {public.LIVE_HOURLY} runs per '
               f'hour, {public.LIVE_DAILY} per day, one at a time. Failed runs count.')
    st.button('Lock live research', on_click=clear_live_session)
    if start:
        st.session_state.pop('live_result', None)
        st.session_state.pop('live_partial', None)
        with st.status('Researching', expanded=True) as status:
            try:
                result = public.run_live_question(
                    st.session_state.get('live_question', ''),
                    lambda message: status.update(label=message), config=live)
            except (public.PublicInputError, public.ServiceBusyError, AdmissionError) as exc:
                status.update(label='Research did not start', state='error')
                st.warning(str(exc))
            except ResearchTimeoutError as exc:
                status.update(label='Research timed out', state='error')
                st.warning(str(exc))
            except ResearchInterrupted as exc:
                status.update(label='Research incomplete', state='error')
                st.session_state['live_partial'] = exc.partial
            except Exception:
                # Gemini quota and overload errors arrive above as ResearchInterrupted
                # with their own reason, so this branch is never a quota problem: it
                # is an unexpected failure on this server (for example, a worker
                # result the app could not read after an update without a reboot).
                status.update(label='Research could not finish', state='error')
                st.error('The run stopped because of an unexpected error on this server. '
                         'No new report was released. Try again in a few minutes; if it '
                         'keeps happening, please let the author know.')
            else:
                st.session_state['live_result'] = result
                status.update(label='Research finished', state='complete')
    render_outcome(st.session_state.get('live_partial'), st.session_state.get('live_result'),
                   key='live_')


def render_live_research(live, usage_db) -> None:
    """Password gate, then the live question form. `live` must be a ready LiveAccessConfig."""
    stored_hash = live.password_hash.get_secret_value()
    unlocked_for = st.session_state.get('live_unlocked_for')
    unlocked = unlocked_for == _fingerprint(stored_hash)
    if unlocked_for is not None and not unlocked:
        clear_live_session()  # the password changed since this tab was unlocked
    from research_agent.ui_theme import render_section
    render_section('Try it live', 'Run the agent on your own question with live web search. '
                   'Access needs a password from the author.')
    with st.container(border=True):
        if unlocked:
            _render_research(live)
        else:
            _render_unlock(stored_hash, usage_db)
