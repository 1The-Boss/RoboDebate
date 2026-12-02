"""RoboDebate demo (owned by B).   python -m streamlit run demo/app.py

Tab 1 runs one scenario live (uses LLM quota; results are cached on disk, so repeats are free).
Tab 2 replays saved runs from logs/ with no LLM at all, which is the safe choice for a live demo.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import streamlit as st  # noqa: E402

from agents.config import load_config  # noqa: E402
from agents.logging_utils import read_log  # noqa: E402
from agents.transcript import render_transcript  # noqa: E402
from backend.plotting import plot_scenario  # noqa: E402

st.set_page_config(page_title="RoboDebate", layout="wide")
st.title("RoboDebate")
st.caption("Agents propose, critique and judge robot paths; every number is checked by Python.")
config = load_config()


def draw(scenario, paths):
    fig, ax = plt.subplots(figsize=(5.5, 5.5))
    plot_scenario(scenario, paths, ax=ax)
    st.pyplot(fig)
    plt.close(fig)


live, replay, animated = st.tabs(["Run a scenario", "Replay saved runs", "Animated replay"])

with live:
    c1, c2, c3 = st.columns(3)
    seed = c1.number_input("Seed", 0, 10_000, 21)
    condition = c2.selectbox("Condition", ["single_agent", "debate_no_verify", "robodebate"], index=2)
    backend = c3.selectbox("Tools", ["inprocess", "mcp", "stub"], index=0)
    if st.button("Run", type="primary"):
        from agents.runner import build_llm, run_debate
        from agents.scenario_utils import ensure_scenario
        from agents.tool_client import make_tool_client

        sid = f"s{int(seed)}-20x20-d5"
        try:
            with st.spinner("Running..."), make_tool_client(backend) as tools:
                result = run_debate(sid, condition, config=config.with_overrides(tool_backend=backend), llm=build_llm(config), tools=tools)
                scenario = ensure_scenario(tools, sid)
                verify = tools.call("get_result", {"result_id": result.final_verify_ref}) if result.final_verify_ref else {}
                astar = tools.call("plan_astar", {"scenario_id": sid})
        except NotImplementedError as exc:
            st.warning(str(exc))
        else:
            left, right = st.columns([1, 1])
            with left:
                draw(scenario, {"final path": result.final_path, "shortest (A*)": astar.get("path", [])})
            with right:
                st.metric("Valid", str(verify.get("valid")))
                st.write({k: verify.get(k) for k in ["length", "length_ratio_vs_optimal", "min_clearance", "cells_below_margin", "first_low_clearance_cell"]})
                st.write(f"LLM calls: {result.llm_calls}, tool calls: {result.tool_calls}")
                if result.error:
                    st.error(result.error)
            with st.expander("Full debate transcript", expanded=True):
                st.markdown(render_transcript(read_log(result.log_path)))

with replay:
    logs = sorted(Path(config.log_dir).glob("*.jsonl"), reverse=True)
    if not logs:
        st.info("No saved runs yet. Run a scenario first.")
    else:
        pick = st.selectbox("Saved run", logs, format_func=lambda p: p.stem)
        st.markdown(render_transcript(read_log(pick)))

with animated:
    import streamlit.components.v1 as components

    from demo.replay import build_replay, render_html

    logs = sorted(Path(config.log_dir).glob("*debate*.jsonl"), reverse=True)
    if not logs:
        st.info("No saved debate runs yet. Run a scenario first.")
    else:
        pick = st.selectbox("Saved debate", logs, format_func=lambda p: p.stem, key="anim_pick")
        try:
            components.html(render_html(build_replay(pick)), height=1500, scrolling=True)
        except (StopIteration, KeyError, ValueError) as exc:
            st.warning(f"Cannot animate this log (incomplete run?): {exc!r}")
