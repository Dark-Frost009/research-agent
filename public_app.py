"""Public BYOK entry point. Does not import the local app or history UI."""
from pathlib import Path
import sys
import time
import math

sys.path.insert(0, str(Path(__file__).resolve().parent / 'src'))

import streamlit as st
from research_agent.incomplete import ResearchInterrupted
from research_agent.public_service import (
    PublicConfig, PublicInputError, ServiceBusyError, AdmissionError,
    ResearchTimeoutError, run_visitor_question,
)


def clear_private_session():
    # This entry point owns the whole session; no history or user data survives.
    for key in list(st.session_state):
        del st.session_state[key]


st.set_page_config(page_title='Research Agent', page_icon='🔎')
try:
    config = PublicConfig()
except Exception:
    st.title('Research Agent')
    st.error('The public service configuration is invalid. Contact the operator.')
    st.stop()

if not config.enabled and not config.auth_preview:
    # Fail closed to the fictional portfolio demo: no sign-in, keys, providers
    # or history. A missing or mistyped flag must never expose anything more.
    # The one exception is password-gated live research on the operator's keys,
    # offered only when every PUBLIC_LIVE_* setting is present and valid.
    try:
        from research_agent.public_access import LiveAccessConfig
        live = LiveAccessConfig()
        live_ready = live.ready
    except Exception:
        live_ready = False
    from research_agent.demo import render_demo
    from research_agent.ui_theme import (
        apply_public_styles, render_footer, render_key_points, render_public_hero,
        render_section)
    apply_public_styles()
    render_public_hero()
    render_key_points()
    if live_ready:
        from research_agent.public_ui import render_live_research
        render_live_research(live, config.usage_db)
    render_section('Sample report', 'A fixed example with fictional sources. No password needed.')
    render_demo(public_mode=True, live_available=live_ready)
    render_footer()
    st.stop()
st.title('Research Agent')
st.write('Research a question using your own Gemini and Tavily API keys.')

if st.user.get('is_logged_in') is not True:
    clear_private_session()
    st.info('Sign in before starting research.')
    if st.button('Sign in with Google'):
        try:
            st.login()
        except Exception:
            st.error('Sign-in is unavailable. Contact the operator.')
    st.stop()
# Do not use an email address or browser-supplied field as tenant identity.
issuer, subject = st.user.get('iss'), st.user.get('sub')
expiry = st.user.get('exp')
if (not isinstance(issuer, str) or not issuer or
        not isinstance(subject, str) or not subject or
        isinstance(expiry, bool) or not isinstance(expiry, (int, float)) or
        not math.isfinite(expiry) or not time.time() < expiry):
    clear_private_session()
    st.error('Your sign-in has expired or is incomplete. Sign out and sign in again.')
    if st.button('Sign out'):
        st.logout()
    st.stop()
identity = (issuer, subject)
if st.session_state.get('_identity') != identity:
    clear_private_session()
    st.session_state['_identity'] = identity
if st.button('Sign out'):
    clear_private_session()
    st.logout()
    st.stop()

if not config.enabled:
    # Authentication can be tested without exposing any credential inputs or
    # starting research. PUBLIC_ENABLED remains the research kill switch.
    st.success('Google sign-in is working. You are signed in.')
    st.info('Live research is disabled during setup. No API keys are needed.')
    st.stop()
if not config.gemini_model.strip():
    st.error('The research model has not been configured. Contact the operator.')
    st.stop()

st.info('Your keys are sent to this server and used to contact Gemini and Tavily. '
        'Provider charges and quotas apply to your accounts. Questions and source '
        'content are sent to those providers. Do not enter confidential information.')
st.caption('This version keeps results in your current session only. It does not '
           'save keys or research to a history database. Download results before leaving.')
st.caption('Usage protection stores a hashed account identifier and run timestamps on this server, '
           'with records older than 24 hours removed at the next admission check. '
           'It stores no keys, questions or reports.')
st.button('Clear keys and results', on_click=clear_private_session)

with st.form('research'):
    st.text_input('Gemini API key', type='password', key='gemini_key', max_chars=512)
    st.text_input('Tavily API key', type='password', key='tavily_key', max_chars=512)
    st.text_area('Research question', key='question', max_chars=2000)
    st.caption('Per run: up to 1 research round, 2 searches, 4 sources and 12 AI calls. '
               'Up to 3 starts per rolling hour and 10 per rolling day per account, '
               'with one active run per account and a three-minute cutoff. Failed runs count. '
               'Shared service limits also apply. These limits are not a price guarantee.')
    st.checkbox('I authorize this run using my keys and understand provider charges may apply.', key='consent')
    submitted = st.form_submit_button('Start research')

if submitted:
    if not st.session_state.consent:
        st.warning('Confirm authorization before starting research.')
    else:
        st.session_state.pop('result', None)
        st.session_state.pop('partial', None)
        with st.status('Researching', expanded=True) as status:
            try:
                result = run_visitor_question(
                    st.session_state.question, lambda message: status.update(label=message),
                    gemini_key=st.session_state.gemini_key,
                    tavily_key=st.session_state.tavily_key, model=config.gemini_model,
                    identity=identity,
                )
            except (PublicInputError, ServiceBusyError, AdmissionError) as exc:
                status.update(label='Research did not start', state='error')
                st.warning(str(exc))
            except ResearchTimeoutError as exc:
                status.update(label='Research timed out', state='error')
                st.warning(str(exc))
            except ResearchInterrupted as exc:
                status.update(label='Research incomplete', state='error')
                st.session_state.partial = exc.partial
            except Exception:
                status.update(label='Research could not finish', state='error')
                st.error('The request could not finish. Check your keys, provider quota, '
                         'and provider availability. No new report was released.')
            else:
                st.session_state.result = result
                status.update(label='Research finished', state='complete')

from research_agent.public_ui import render_outcome
render_outcome(st.session_state.get('partial'), st.session_state.get('result'))
