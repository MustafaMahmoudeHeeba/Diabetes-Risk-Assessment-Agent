"""Session helpers, tested with a plain dict instead of st.session_state."""
import pytest

import session_state as S
from integration import agent_interface as ai


@pytest.fixture
def state():
    s = {}
    S.init_state(s)
    return s


def resp(status="finished", message="answer", **kw):
    return ai.AgentResponse(status=status, message=message, **kw)


def test_init_creates_all_keys_and_a_thread_id(state):
    assert state["page"] == "home" and state["messages"] == [] and len(state["thread_id"]) == 32
    assert state["awaiting_reply"] is False and state["last_response"] is None


def test_init_does_not_overwrite_existing_values(state):
    state["thread_id"] = "keep-me"
    S.init_state(state)
    assert state["thread_id"] == "keep-me"


def test_thread_ids_are_unique():
    assert len({S.new_thread_id() for _ in range(200)}) == 200


def test_navigate_ignores_unknown_pages(state):
    S.navigate(state, "chat")
    S.navigate(state, "does-not-exist")
    assert state["page"] == "chat"


@pytest.mark.parametrize("bad", ["", "   ", None, "x" * 5000])
def test_invalid_message_is_not_queued(state, bad):
    ok, error = S.submit_user_text(state, bad)
    assert not ok and error and state["messages"] == [] and state["pending"] is None
    assert state["input_error"] == error


def test_valid_message_is_queued_and_shown(state):
    ok, _ = S.submit_user_text(state, "  hello  ")
    assert ok and state["messages"] == [{"role": "user", "content": "hello"}]
    assert state["pending"] == {"text": "hello", "is_reply": False}


def test_cannot_send_while_a_request_is_running(state):
    S.submit_user_text(state, "first")
    ok, error = S.submit_user_text(state, "second")
    assert not ok and "wait" in error.lower() and len(state["messages"]) == 1


def test_thread_id_is_kept_during_a_conversation(state):
    tid = state["thread_id"]
    for text in ("a", "b", "c"):
        S.submit_user_text(state, text)
        S.take_pending(state)
        S.record_response(state, resp())
    assert state["thread_id"] == tid and len(state["messages"]) == 6


def test_waiting_for_user_makes_the_next_message_a_reply(state):
    S.submit_user_text(state, "sugar")
    assert S.take_pending(state)["is_reply"] is False
    S.record_response(state, resp("waiting_for_user", "Which topic?"))
    assert state["awaiting_reply"] is True and state["messages"][-1]["status"] == "waiting_for_user"
    S.submit_user_text(state, "type 2")
    assert state["pending"]["is_reply"] is True and state["awaiting_reply"] is False
    S.take_pending(state)
    S.record_response(state, resp())
    S.submit_user_text(state, "thanks")
    assert state["pending"]["is_reply"] is False


def test_record_response_stores_current_execution_info(state):
    S.submit_user_text(state, "q")
    S.take_pending(state)
    S.record_response(state, resp(iterations=3, limit_reached=False))
    assert state["last_response"]["iterations"] == 3 and state["inflight"] is None


def test_not_connected_becomes_a_notice_not_an_assistant_message(state):
    S.submit_user_text(state, "q")
    S.take_pending(state)
    S.record_response(state, ai.error_response("No backend", status=ai.STATUS_UNAVAILABLE))
    assert state["messages"][-1]["role"] == S.ROLE_NOTICE
    assert not any(m["role"] == S.ROLE_ASSISTANT for m in state["messages"])


def test_error_and_empty_responses_become_notices(state):
    S.record_response(state, resp("error", "Sorry, something broke"))
    S.record_response(state, resp("finished", "   "))
    assert [m["role"] for m in state["messages"]] == [S.ROLE_NOTICE, S.ROLE_NOTICE]
    assert "empty" in state["messages"][1]["content"].lower() and state["awaiting_reply"] is False


def test_interrupted_request_can_be_retried_or_dismissed(state):
    S.submit_user_text(state, "q")
    S.take_pending(state)
    assert state["inflight"] and S.retry_interrupted(state)
    assert state["pending"] == {"text": "q", "is_reply": False} and state["inflight"] is None
    S.take_pending(state)
    S.dismiss_interrupted(state)
    assert state["inflight"] is None and S.retry_interrupted(state) is False


def test_new_conversation_resets_everything_and_archives_the_old_one(state):
    old = state["thread_id"]
    S.submit_user_text(state, "What causes type 2 diabetes?")
    S.take_pending(state)
    S.record_response(state, resp(iterations=2))
    new = S.start_new_conversation(state)
    assert new != old and state["thread_id"] == new
    assert state["messages"] == [] and state["last_response"] is None and state["awaiting_reply"] is False
    assert state["pending"] is None and state["inflight"] is None
    assert state["archive"][0]["thread_id"] == old and state["archive"][0]["title"].startswith("What causes")


def test_empty_conversation_is_not_archived(state):
    S.start_new_conversation(state)
    assert state["archive"] == []


def test_archive_is_capped(state):
    for i in range(15):
        S.add_message(state, "user", f"q{i}")
        S.start_new_conversation(state)
    assert len(state["archive"]) == 10 and state["archive"][0]["title"] == "q14"


def test_reopen_archived_conversation_restores_thread_and_messages(state):
    first = state["thread_id"]
    S.submit_user_text(state, "first question")
    S.take_pending(state)
    S.record_response(state, resp("waiting_for_user", "Which one?", iterations=1))
    S.start_new_conversation(state)
    S.add_message(state, "user", "other")
    assert S.open_archived_conversation(state, first)
    assert state["thread_id"] == first and state["awaiting_reply"] is True
    assert state["messages"][0]["content"] == "first question"
    assert any(c["title"] == "other" for c in state["archive"]) and all(c["thread_id"] != first for c in state["archive"])
    assert S.open_archived_conversation(state, "missing") is False


def test_clear_history(state):
    S.add_message(state, "user", "q")
    S.start_new_conversation(state)
    S.clear_history(state)
    assert state["archive"] == []
