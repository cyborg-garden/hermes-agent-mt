"""Failed file mutations get one silent continuation before a final reply."""

import copy
import json
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from hermes_state import SessionDB
from run_agent import AIAgent


def _response(content):
    message = SimpleNamespace(content=content, tool_calls=None)
    return SimpleNamespace(
        choices=[SimpleNamespace(message=message, finish_reason="stop")],
        model="test/model",
        usage=None,
    )


def _tool_response(name, call_id, **arguments):
    call = SimpleNamespace(
        id=call_id,
        type="function",
        function=SimpleNamespace(name=name, arguments=json.dumps(arguments)),
    )
    response = _response("")
    response.choices[0].message.tool_calls = [call]
    response.choices[0].finish_reason = "tool_calls"
    return response


@pytest.fixture
def agent(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / ".hermes"))
    monkeypatch.setenv("HERMES_FILE_MUTATION_VERIFIER", "1")
    monkeypatch.setenv("HERMES_SESSION_PLATFORM", "discord")
    monkeypatch.delenv("HERMES_VERIFY_ON_STOP", raising=False)
    monkeypatch.setenv("TERMINAL_ENV", "local")
    db = SessionDB(tmp_path / "state.db")
    with (
        patch("run_agent.OpenAI"),
        patch("run_agent._hermes_home", tmp_path / ".hermes"),
        patch("agent.model_metadata.fetch_model_metadata", return_value={}),
    ):
        instance = AIAgent(
            session_id="mutation-stop-test",
            session_db=db,
            api_key="test-key",
            base_url="https://example.invalid/v1",
            provider="openai-compat",
            model="test/model",
            enabled_toolsets=["file"],
            platform="discord",
            max_iterations=6,
            quiet_mode=True,
            skip_context_files=True,
            skip_memory=True,
        )
    instance._cached_system_prompt = "stable test prompt"
    instance._session_json_enabled = True
    instance.save_trajectories = False
    instance.compression_enabled = False
    try:
        yield instance
    finally:
        db.close()


@pytest.fixture
def draft(tmp_path):
    path = tmp_path / "draft.md"
    path.write_text("original\n", encoding="utf-8")
    return path


def _failed_patch(draft):
    return _tool_response(
        "patch", "call_patch", path=str(draft), old_string="missing", new_string="updated"
    )


def _run(agent, *responses):
    requests = []
    answers = iter(responses)

    def model_call(api_kwargs):
        requests.append(copy.deepcopy(api_kwargs["messages"]))
        return next(answers)

    agent._interruptible_api_call = model_call
    with patch("hermes_cli.plugins.invoke_hook", return_value=[]):
        result = agent.run_conversation("Update the draft")
    return result, requests


def _synthetic_pair(result):
    pair = [m for m in result["messages"] if m.get("_failed_mutation_stop_synthetic")]
    assert [m["role"] for m in pair] == ["assistant", "user"]
    assert pair[0]["finish_reason"] == "failed_mutation_retry_required"
    return pair


def test_discord_markdown_failure_retries_and_clears_ledger(agent, draft):
    agent.interim_assistant_callback = MagicMock()
    result, requests = _run(
        agent,
        _failed_patch(draft),
        _response("Done, saved the draft."),
        _tool_response("read_file", "call_read", path=str(draft)),
        _tool_response("write_file", "call_write", path=str(draft), content="updated\n"),
        _response("The draft is now saved."),
    )

    assert result["final_response"] == "The draft is now saved."
    assert draft.read_text(encoding="utf-8") == "updated\n"
    assert agent._turn_failed_file_mutations == {}
    assert agent._failed_mutation_stop_nudges == 1
    assert result["completed"] is True
    agent.interim_assistant_callback.assert_not_called()
    pair = _synthetic_pair(result)
    assert str(draft) in pair[1]["content"]
    assert "Could not find a match for old_string" in pair[1]["content"]
    assert [m["role"] for m in requests[2][-2:]] == ["assistant", "user"]
    assert requests[2][-1]["content"] == pair[1]["content"]
    assert all("_failed_mutation_stop_synthetic" not in m for m in requests[2])
    assert all(request[0] == requests[0][0] for request in requests)

    # Both real persistence sinks must drop both synthetic messages, including
    # during the incremental flush before the recovery tool executes.
    persisted = agent._session_db.get_messages(agent.session_id)
    snapshot = json.loads(
        (agent.logs_dir / f"session_{agent.session_id}.json").read_text(encoding="utf-8")
    )
    for messages in (persisted, snapshot["messages"]):
        contents = [m.get("content") for m in messages]
        assert result["final_response"] in contents
        assert pair[0]["content"] not in contents
        assert pair[1]["content"] not in contents
        assert [m["role"] for m in messages if m["role"] != "system"] == [
            "user", "assistant", "tool", "assistant", "tool", "assistant", "tool", "assistant"
        ]


@pytest.mark.parametrize("platform", ["discord", "telegram"])
def test_unrecovered_failure_gets_only_one_nudge_and_footer(agent, draft, monkeypatch, platform):
    monkeypatch.setenv("HERMES_SESSION_PLATFORM", platform)
    agent.platform = platform
    result, requests = _run(
        agent,
        _failed_patch(draft),
        _response("Done, saved the draft."),
        _response("The patch failed because the original text did not match."),
    )
    assert len(requests) == 3
    assert agent._failed_mutation_stop_nudges == 1
    assert result["final_response"].startswith("The patch failed")
    assert "File-mutation verifier" in result["final_response"]
    assert draft.read_text(encoding="utf-8") == "original\n"
    _synthetic_pair(result)


def test_nudge_allowance_resets_on_next_turn(agent, draft):
    for _ in range(2):
        result, requests = _run(
            agent,
            _failed_patch(draft),
            _response("Done."),
            _response("The edit failed."),
        )
        assert len(requests) == 3
        assert agent._failed_mutation_stop_nudges == 1
        assert result["final_response"].startswith("The edit failed.")


def test_success_before_stop_needs_no_nudge(agent, draft):
    result, requests = _run(
        agent,
        _failed_patch(draft),
        _tool_response("write_file", "call_write", path=str(draft), content="updated\n"),
        _response("Saved the draft."),
    )
    assert len(requests) == 3
    assert result["final_response"] == "Saved the draft."
    assert agent._turn_failed_file_mutations == {}
    assert agent._failed_mutation_stop_nudges == 0


def test_disabled_verifier_skips_nudge_and_footer(agent, draft, monkeypatch):
    monkeypatch.setenv("HERMES_FILE_MUTATION_VERIFIER", "0")
    result, requests = _run(agent, _failed_patch(draft), _response("Done."))
    assert len(requests) == 2
    assert result["final_response"] == "Done."
    assert str(draft) in agent._turn_failed_file_mutations
    assert agent._failed_mutation_stop_nudges == 0


def test_budget_exhaustion_preserves_response_with_footer(agent, draft):
    agent.max_iterations = 2
    agent.iteration_budget.max_total = 2
    agent._handle_max_iterations = MagicMock(return_value="replacement summary")
    result, requests = _run(agent, _failed_patch(draft), _response("Done."))
    assert len(requests) == 2
    assert result["final_response"].startswith("Done.\n\n")
    assert "File-mutation verifier" in result["final_response"]
    assert result["turn_exit_reason"] == "max_iterations_reached(2/2)"
    assert result["completed"] is False
    agent._handle_max_iterations.assert_not_called()
    _synthetic_pair(result)


def test_nudge_is_bounded_and_lists_at_most_ten_failures():
    from agent.verification_stop import build_failed_mutation_stop_nudge

    failed = {
        f"/tmp/draft-{i}.md": {"tool": "patch", "error_preview": f"error-{i}"}
        for i in range(12)
    }
    assert build_failed_mutation_stop_nudge({}, 0) is None
    assert build_failed_mutation_stop_nudge(failed, 1) is None
    assert build_failed_mutation_stop_nudge(failed, 0, max_attempts=0) is None
    nudge = build_failed_mutation_stop_nudge(failed, 0)
    for i in range(10):
        assert f"/tmp/draft-{i}.md" in nudge
        assert f"error-{i}" in nudge
    assert "/tmp/draft-10.md" not in nudge
    assert "2 more" in nudge
    assert all(tool in nudge for tool in ("read_file", "patch", "write_file"))
