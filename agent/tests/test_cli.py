"""CLI tests with a fake run_agent."""
from agent.cli import main


def _run(inputs, results):
    calls, it = [], iter(inputs)

    def fake_run(text, thread_id, is_reply):
        calls.append((text, thread_id, is_reply))
        return results.pop(0)

    def fake_input(_prompt):
        value = next(it)
        if isinstance(value, BaseException):
            raise value
        return value

    code = main(run_agent_fn=fake_run, input_fn=fake_input)
    return code, calls


def test_empty_input_ignored_and_exit(capsys):
    code, calls = _run(["", "   ", "exit"], [])
    assert code == 0 and calls == []


def test_reply_flag_follows_waiting_status():
    results = [{"status": "waiting_for_user", "message": "age?", "iterations": 1, "limit_reached": False},
               {"status": "finished", "message": "done", "iterations": 2, "limit_reached": False},
               {"status": "finished", "message": "next", "iterations": 1, "limit_reached": False}]
    _, calls = _run(["am I at risk", "40", "another question", "quit"], results)
    assert [c[2] for c in calls] == [False, True, False]
    assert calls[0][1] == calls[1][1] == calls[2][1]  # one thread


def test_new_command_starts_new_thread():
    results = [{"status": "finished", "message": "a"}, {"status": "finished", "message": "b"}]
    _, calls = _run(["q1", "/new", "q2", "exit"], results)
    assert calls[0][1] != calls[1][1] and calls[1][2] is False


def test_ctrl_c_and_eof_exit_cleanly():
    assert _run([KeyboardInterrupt()], [])[0] == 0
    assert _run([EOFError()], [])[0] == 0


def test_run_agent_exception_does_not_crash(capsys):
    def bad(*a):
        raise RuntimeError("boom")
    it = iter(["hello", "exit"])
    assert main(run_agent_fn=bad, input_fn=lambda _p: next(it)) == 0
    assert "Traceback" not in capsys.readouterr().out
