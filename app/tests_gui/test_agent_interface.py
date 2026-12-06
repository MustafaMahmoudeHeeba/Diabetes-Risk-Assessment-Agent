"""Response normalization, optional fields, error handling and input validation. No backend needed."""
import pytest

from integration import agent_interface as ai


# ----------------------------------------------------------------------------- normalization
def test_four_guaranteed_fields_only():
    r = ai.normalize_response({"status": "finished", "message": "Hello", "iterations": 2, "limit_reached": False})
    assert (r.status, r.message, r.iterations, r.limit_reached) == ("finished", "Hello", 2, False)
    assert r.tools_used is None and r.tool_history is None  # unavailable, NOT empty
    assert r.from_backend is True


def test_missing_everything_becomes_unknown_and_none():
    r = ai.normalize_response({})
    assert r.status == "unknown" and r.message == ""
    assert r.iterations is None and r.limit_reached is None
    assert r.tools_used is None and r.tool_history is None


@pytest.mark.parametrize("raw", [None, "text", 42, ["status"], object()])
def test_non_mapping_is_an_error_response(raw):
    r = ai.normalize_response(raw)
    assert r.status == "error" and r.has_message and r.from_backend is False


def test_status_is_lowercased_and_blank_status_is_unknown():
    assert ai.normalize_response({"status": " Finished "}).status == "finished"
    assert ai.normalize_response({"status": "   "}).status == "unknown"
    assert ai.normalize_response({"status": 5}).status == "unknown"


@pytest.mark.parametrize("value,expected", [(3, 3), (3.0, 3), (0, 0), (-1, None), (2.5, None), ("3", None), (True, None), (None, None)])
def test_iterations_are_validated(value, expected):
    assert ai.normalize_response({"status": "finished", "iterations": value}).iterations == expected


def test_limit_reached_must_be_a_real_bool():
    assert ai.normalize_response({"limit_reached": True}).limit_reached is True
    assert ai.normalize_response({"limit_reached": "yes"}).limit_reached is None
    assert ai.normalize_response({"limit_reached": 1}).limit_reached is None


def test_none_message_becomes_empty_text():
    r = ai.normalize_response({"status": "finished", "message": None})
    assert r.message == "" and r.has_message is False


# ----------------------------------------------------------------------------- tools
def test_tool_history_is_normalized_and_tools_used_is_derived_from_it():
    raw = {
        "status": "finished",
        "message": "x",
        "tool_history": [
            {"name": "search_health_documents", "ok": True, "input_summary": "q", "output_summary": "4 passages",
             "sources": [{"title": "CDC Basics", "locator": "page 2"}]},
            {"tool": "query_diabetes_graph", "status": "failed", "error": "tool_failed: down"},
            {"name": "search_health_documents", "ok": True},
            {"no_name": True},  # dropped
            "predict_diabetes_risk",  # plain string accepted
            123,  # dropped
        ],
    }
    r = ai.normalize_response(raw)
    assert [e.name for e in r.tool_history] == ["search_health_documents", "query_diabetes_graph", "search_health_documents", "predict_diabetes_risk"]
    assert r.tool_history[0].sources == ("CDC Basics (page 2)",)
    assert r.tool_history[1].ok is False and r.tool_history[1].error == "tool_failed: down"
    assert r.tool_history[3].ok is None
    assert r.tools_used == ["search_health_documents", "query_diabetes_graph", "predict_diabetes_risk"]


def test_explicit_empty_history_means_no_tools_not_unavailable():
    r = ai.normalize_response({"status": "finished", "tool_history": [], "tools_used": []})
    assert r.tool_history == [] and r.tools_used == []


def test_tools_used_given_without_history():
    r = ai.normalize_response({"status": "finished", "tools_used": ["a", "a", " b ", "", 7]})
    assert r.tools_used == ["a", "b"] and r.tool_history is None


def test_invalid_history_type_is_unavailable():
    r = ai.normalize_response({"status": "finished", "tool_history": "oops", "tools_used": "oops"})
    assert r.tool_history is None and r.tools_used is None


def test_long_summaries_are_clipped():
    r = ai.normalize_response({"tool_history": [{"name": "t", "input_summary": "x" * 5000}]})
    assert len(r.tool_history[0].input_summary) <= 300


def test_to_dict_is_plain_data():
    d = ai.normalize_response({"status": "finished", "message": "m", "tool_history": [{"name": "t", "ok": True}]}).to_dict()
    assert d["tool_history"][0]["name"] == "t" and isinstance(d, dict)


# ----------------------------------------------------------------------------- validation
@pytest.mark.parametrize("text", ["", "   ", "\n\t ", None, 5, "\x00\x01"])
def test_empty_or_invalid_input_is_rejected(text):
    assert ai.validate_user_text(text).ok is False


def test_input_is_stripped_and_control_characters_removed():
    v = ai.validate_user_text("  What is\x00 HbA1c?\n ")
    assert v.ok and v.text == "What is HbA1c?"


def test_too_long_input_is_rejected_with_a_clear_message():
    v = ai.validate_user_text("a" * 2001)
    assert not v.ok and "2,000" in v.error
    assert ai.validate_user_text("a" * 2000).ok


def test_arabic_text_is_accepted():
    assert ai.validate_user_text("ما هي أعراض السكري؟").ok


# ----------------------------------------------------------------------------- call_agent
class FakeBackend:
    name = "fake"
    capabilities = ai.BackendCapabilities(connected=True)

    def __init__(self, result=None, exc=None):
        self.result, self.exc, self.calls = result, exc, []

    def run(self, user_text, thread_id, is_reply=False):
        self.calls.append((user_text, thread_id, is_reply))
        if self.exc:
            raise self.exc
        return self.result

    def get_service_status(self):
        return None


def test_call_agent_passes_arguments_and_normalizes():
    fb = FakeBackend({"status": "waiting_for_user", "message": "Which type?", "iterations": 1, "limit_reached": False})
    r = ai.call_agent("  hi  ", "thread-1", True, backend=fb)
    assert fb.calls == [("hi", "thread-1", True)]
    assert r.is_waiting and r.message == "Which type?" and r.elapsed_seconds is not None


def test_call_agent_rejects_empty_input_without_calling_backend():
    fb = FakeBackend({})
    r = ai.call_agent("   ", "t", backend=fb)
    assert r.status == "error" and fb.calls == []


def test_call_agent_requires_thread_id():
    fb = FakeBackend({})
    assert ai.call_agent("hello", "", backend=fb).status == "error" and fb.calls == []


def test_backend_exception_is_contained_and_leaks_no_text():
    fb = FakeBackend(exc=ValueError("secret user text and key abc123"))
    r = ai.call_agent("hello", "t", backend=fb)
    assert r.status == "error" and "ValueError" in r.message
    assert "abc123" not in r.message and "secret" not in r.message


def test_backend_error_status_is_passed_through():
    fb = FakeBackend({"status": "error", "message": "Sorry, the agent hit an unexpected problem (X).", "iterations": 0, "limit_reached": False})
    r = ai.call_agent("hello", "t", backend=fb)
    assert r.is_error and r.from_backend and "unexpected problem" in r.message


def test_garbage_backend_result_does_not_crash():
    assert ai.call_agent("hello", "t", backend=FakeBackend("nonsense")).status == "error"


# ----------------------------------------------------------------------------- placeholder / selection
def test_default_backend_is_the_placeholder_and_never_invents_an_answer():
    r = ai.call_agent("What is diabetes?", "t")
    assert r.status == "unavailable" and r.from_backend is False
    assert r.iterations is None and r.tools_used is None and r.tool_history is None
    assert ai.get_backend().capabilities == ai.BackendCapabilities()
    assert ai.get_service_status() is None


def test_requesting_langgraph_without_the_project_falls_back_to_placeholder(monkeypatch):
    from integration import langgraph_backend

    monkeypatch.setenv("GUI_BACKEND", "langgraph")
    monkeypatch.setattr(langgraph_backend, "find_project_root", lambda start=None: None)  # simulate "no project here"
    backend = ai.get_backend()
    assert isinstance(backend, ai.PlaceholderBackend) and backend.reason
    assert ai.call_agent("hello", "t").status == "unavailable"


def test_set_backend_overrides_selection():
    fb = FakeBackend({"status": "finished", "message": "ok"})
    ai.set_backend(fb)
    assert ai.get_backend() is fb


def test_service_status_failure_is_contained():
    class Boom(FakeBackend):
        def get_service_status(self):
            raise RuntimeError("x")

    out = ai.get_service_status(Boom({}))
    assert out and out[0].state == ai.SERVICE_UNKNOWN
