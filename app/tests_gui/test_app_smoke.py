"""Runs the real Streamlit script with streamlit.testing (no browser, no backend, no network).

A fake backend is used ONLY inside these tests to exercise the GUI's behaviour; the app itself never ships one.
"""
import pytest
from streamlit.testing.v1 import AppTest

from integration import agent_interface as ai
from gui_config import SUGGESTED_QUESTIONS

APP = str(__import__("pathlib").Path(__file__).resolve().parent.parent / "streamlit_app.py")


class ScriptedBackend:
    name = "scripted test backend"
    capabilities = ai.BackendCapabilities(connected=True, tool_metadata=True, service_status=True, ml_via_chat=True)

    def __init__(self, replies):
        self.replies, self.calls = list(replies), []

    def run(self, user_text, thread_id, is_reply=False):
        self.calls.append((user_text, thread_id, is_reply))
        return self.replies.pop(0)

    def get_service_status(self):
        return [ai.ServiceStatus("Test service", ai.SERVICE_READY, "ok")]


def app():
    return AppTest.from_file(APP, default_timeout=30).run()


def click(at, label):
    next(b for b in at.button if b.label == label).click()
    return at.run()


def texts(at):
    """All markdown on the page except the injected <style> block."""
    return " ".join(m.value for m in at.markdown if not m.value.lstrip().startswith("<style>"))


def test_home_renders_without_errors_and_has_cta():
    at = app()
    assert not at.exception
    body = texts(at)
    for needle in ("ML Risk Assessment", "Medical Knowledge Retrieval", "Knowledge Graph Insights", "How it works", "does not provide medical diagnosis"):
        assert needle in body
    assert any(b.label == "Start assessment / Ask AI" for b in at.button)


def test_no_fabricated_numbers_on_home():
    body = texts(app()).lower()
    for banned in ("patients", "accuracy", "% ", "auc"):
        assert banned not in body


def test_cta_opens_chat_and_shows_four_suggestions():
    at = click(app(), "Start assessment / Ask AI")
    assert at.session_state["page"] == "chat" and not at.exception
    labels = [b.label for b in at.button]
    for q in SUGGESTED_QUESTIONS:
        assert q in labels
    assert "Ask a question about diabetes" in texts(at)


def test_not_connected_shows_notice_and_never_an_assistant_answer():
    at = click(app(), "Start assessment / Ask AI")
    at = click(at, SUGGESTED_QUESTIONS[0])
    assert not at.exception
    roles = [m.name for m in at.chat_message]
    assert roles == ["user"]  # the user's message only: no fake assistant bubble
    assert "Backend not connected" in texts(at)
    assert at.session_state["messages"][-1]["role"] == "notice"
    assert at.session_state["last_response"]["status"] == "unavailable"


def test_sidebar_does_not_claim_services_are_connected_by_default():
    body = texts(app())
    assert "Not connected" in body and "not provided by the current integration" in body
    assert "Connection verified" not in body


def test_full_conversation_with_follow_up_reply_and_monitor():
    backend = ScriptedBackend([
        {"status": "waiting_for_user", "message": "Which type of diabetes do you mean?", "iterations": 1, "limit_reached": False},
        {"status": "finished", "message": "Type 2 is the most common form.", "iterations": 3, "limit_reached": False,
         "tools_used": ["search_health_documents"],
         "tool_history": [{"name": "search_health_documents", "ok": True, "input_summary": 'search "type 2"', "output_summary": "4 passage(s)"}]},
    ])
    ai.set_backend(backend)
    at = click(app(), "AI Assistant")
    tid = at.session_state["thread_id"]

    at.chat_input[0].set_value("sugar").run()
    assert not at.exception
    assert at.session_state["awaiting_reply"] is True
    assert backend.calls[0] == ("sugar", tid, False)
    assert "Which type of diabetes do you mean?" in texts(at)
    assert "The assistant is waiting for your answer" in texts(at)

    at.chat_input[0].set_value("type 2").run()
    assert backend.calls[1] == ("type 2", tid, True)  # reply flag + same thread id
    assert at.session_state["thread_id"] == tid and at.session_state["awaiting_reply"] is False
    body = texts(at)
    assert "Type 2 is the most common form." in body
    assert "3<span class='of'> / 5</span>" in body  # iterations from the backend, max 5
    assert "Medical documents (RAG)" in body and "search &quot;type 2&quot;" in body.replace('"', "&quot;")


def test_missing_optional_fields_show_not_available():
    ai.set_backend(ScriptedBackend([{"status": "finished", "message": "Answer.", "iterations": 2, "limit_reached": False}]))
    at = click(app(), "AI Assistant")
    at.chat_input[0].set_value("hello there").run()
    body = texts(at)
    assert not at.exception
    assert body.count("Not available from backend") >= 3  # tools used, history, (timeline note)
    assert "No tools were called" not in body  # unknown is not the same as none


def test_backend_error_status_is_shown_as_error_notice():
    ai.set_backend(ScriptedBackend([{"status": "error", "message": "Sorry, the agent hit an unexpected problem (X).", "iterations": 0, "limit_reached": False}]))
    at = click(app(), "AI Assistant")
    at.chat_input[0].set_value("hello there").run()
    assert not at.exception and "did not complete" in texts(at) and "unexpected problem" in texts(at)
    assert [m.name for m in at.chat_message] == ["user"]


def test_whitespace_message_is_rejected_without_calling_backend():
    backend = ScriptedBackend([])
    ai.set_backend(backend)
    at = click(app(), "AI Assistant")
    at.chat_input[0].set_value("     ").run()
    assert backend.calls == [] and at.session_state["messages"] == []
    assert "Please type a message" in texts(at)


def test_new_conversation_resets_chat_thread_and_monitor():
    backend = ScriptedBackend([{"status": "finished", "message": "A.", "iterations": 1, "limit_reached": False}])
    ai.set_backend(backend)
    at = click(app(), "AI Assistant")
    old = at.session_state["thread_id"]
    at.chat_input[0].set_value("first question").run()
    assert at.session_state["last_response"] is not None
    at = click(at, "New conversation")
    assert at.session_state["thread_id"] != old
    assert at.session_state["messages"] == [] and at.session_state["last_response"] is None
    assert "No request yet" in texts(at)
    assert at.session_state["archive"][0]["thread_id"] == old


def test_service_status_only_appears_after_the_adapter_reports_it():
    ai.set_backend(ScriptedBackend([]))
    at = app()
    assert "Services have not been checked yet." in texts(at)
    at = click(at, "Check services")
    assert "Test service" in texts(at) and "Ready" in texts(at)


def test_risk_page_has_no_form_and_explains_integration():
    at = click(app(), "Risk Assessment")
    assert not at.exception and "Requires backend integration" in texts(at)
    assert len(at.number_input) == 0 and len(at.slider) == 0 and len(at.selectbox) == 0


def test_risk_page_with_connected_backend_routes_to_chat():
    backend = ScriptedBackend([{"status": "waiting_for_user", "message": "How old are you?", "iterations": 1, "limit_reached": False}])
    ai.set_backend(backend)
    at = click(app(), "Risk Assessment")
    assert len(at.number_input) == 0
    at = click(at, "Request an estimate in the chat")
    assert at.session_state["page"] == "chat" and backend.calls and "How old are you?" in texts(at)


def test_about_page_renders():
    at = click(app(), "About Project")
    assert not at.exception and "How it is built" in texts(at)


def test_hostile_text_is_not_rendered_as_html():
    ai.set_backend(ScriptedBackend([{"status": "finished", "message": "<script>alert(1)</script> done", "iterations": 1, "limit_reached": False,
                                     "tool_history": [{"name": "<img src=x onerror=alert(1)>", "ok": True, "input_summary": "<b>x</b>"}]}]))
    at = click(app(), "AI Assistant")
    at.chat_input[0].set_value("<b>hi</b>").run()
    assert not at.exception
    html_blocks = texts(at)
    assert "<img src=x" not in html_blocks and "<b>x</b>" not in html_blocks  # custom HTML is escaped
