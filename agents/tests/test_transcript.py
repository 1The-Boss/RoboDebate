import tempfile

from agents.baseline import run_single_agent
from agents.logging_utils import RunLogger, read_log
from agents.tests.helpers import ScriptedLLM, call, finish, good_final
from agents.tool_client import InProcessToolClient
from agents.transcript import main, render_transcript


def test_baseline_log_renders_readably():
    with tempfile.TemporaryDirectory() as d:
        log = RunLogger("t1", d)
        run_single_agent("s21-20x20-d5", ScriptedLLM([call("plan_astar", reasoning="Start with the shortest path."),
                                                       finish(good_final("res_astar_0001"), reasoning="Good enough.")]),
                         InProcessToolClient(), log)
        text = render_transcript(read_log(log.log_path))
    assert text.startswith("# Transcript: t1") and "## baseline" in text
    assert "Calls `plan_astar`" in text and "*Start with the shortest path.*" in text
    assert "← `plan_astar`: result_id=" in text and "length=38" in text
    assert "**Final answer**" in text and "res_astar_0001" in text and "Larger lambda" in text
    assert '"path"' not in text and "[[0, 0]" not in text  # long paths never flood the transcript


def test_unknown_payloads_fall_back_to_json_and_errors_are_flagged():
    events = [
        {"run_id": "r", "seq": 0, "ts": "t", "node": "gate", "kind": "gate", "payload": {"claim": 1, "status": "unverified"}},
        {"run_id": "r", "seq": 1, "ts": "t", "node": "critique", "kind": "message", "payload": {"weird": [1, 2]}},
        {"run_id": "r", "seq": 2, "ts": "t", "node": "critique", "kind": "error", "payload": {"error": "boom"}},
        {"run_id": "r", "seq": 3, "ts": "t", "node": "judge", "kind": "verdict", "payload": {"winner": "safety"}},
    ]
    text = render_transcript(events)
    assert "Gate: " in text and '"unverified"' in text and '{"weird": [1, 2]}' in text
    assert "⚠" in text and "- **winner**: \"safety\"" in text and "## critique" in text and text.count("## critique") == 1


def test_empty_log():
    assert "empty" in render_transcript([])


def test_directory_input_combines_logs_in_filename_order():
    with tempfile.TemporaryDirectory() as d:
        log_dir = tempfile.TemporaryDirectory(dir=d)
        try:
            for run_id in ("b", "a"):
                RunLogger(run_id, log_dir.name).event("node", "message", {"text": run_id})
            output = f"{d}/transcripts.md"

            main([log_dir.name, "--out", output])

            with open(output, encoding="utf-8") as fh:
                text = fh.read()
        finally:
            log_dir.cleanup()

    assert text.index("# Transcript: a") < text.index("# Transcript: b")
    assert "\n\n---\n\n" in text


def test_directory_input_without_logs_is_an_error():
    import pytest

    with tempfile.TemporaryDirectory() as d:
        with pytest.raises(SystemExit) as exc:
            main([d])
    assert exc.value.code == 2


def test_rejected_tool_call_is_marked():
    ev = [{"run_id": "r", "seq": 0, "ts": "t", "node": "n", "kind": "tool_call", "payload": {"tool": "get_scenario", "args": {}, "rejected": True}}]
    assert "rejected" in render_transcript(ev)


def test_debate_log_renders_proposals_claims_gate_and_verdict():
    from agents.debate import run_debate_condition
    from agents.tests.helpers import DebateFakeLLM

    with tempfile.TemporaryDirectory() as d:
        log = RunLogger("t2", d)
        run_debate_condition("s21-20x20-d5", "robodebate", DebateFakeLLM(will_revise={"efficiency": True}), InProcessToolClient(), log, engine="walk")
        text = render_transcript(read_log(log.log_path))
    for expected in ("## propose:efficiency", "## critique:safety", "## rebut:efficiency", "## revise:efficiency", "## verify", "## judge",
                     "**Proposal** by safety", "**Critique**", "**Rebuttal**", "Evidence gate (enforced)", "**verified**", "**unverified**",
                     "Verification (ok=True)", "**winner**", "debate started"):
        assert expected in text, expected
    assert '"path"' not in text
