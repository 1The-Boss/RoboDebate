"""RoboDebate demo   python -m streamlit run demo/app.py

Tab 1 runs one scenario live (uses LLM quota; results are cached on disk, so repeats are free).
Tab 2 animates a saved debate run from logs/ with no LLM at all, which is the safe choice for a live demo.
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
from urllib.parse import urlparse  # noqa: E402

st.caption(f"LLM: {config.model} via {urlparse(config.base_url).netloc}  |  API key: {'set' if config.api_key else 'MISSING'}")


def draw(scenario, paths):
    fig, ax = plt.subplots(figsize=(5.5, 5.5))
    plot_scenario(scenario, paths, ax=ax)
    st.pyplot(fig)
    plt.close(fig)


DEBATE_LOG_GLOB = "*debate*.jsonl"


def animatable(path) -> bool:
    """A log can only be animated if the debate got past proposing and reached a judge verdict."""
    try:
        proposals = verdict = False
        for e in read_log(path):
            proposals = proposals or (e["kind"] == "message" and e["payload"].get("stage") == "proposal")
            verdict = verdict or (e["kind"] == "verdict" and e["node"] == "judge")
            if proposals and verdict:
                return True
    except (OSError, ValueError):
        return False
    return False


def animatable(path) -> bool:
    """A log can only be animated if the debate got past proposing and reached a judge verdict."""
    try:
        proposals = verdict = False
        for e in read_log(path):
            proposals = proposals or (e["kind"] == "message" and e["payload"].get("stage") == "proposal")
            verdict = verdict or (e["kind"] == "verdict" and e["node"] == "judge")
            if proposals and verdict:
                return True
    except (OSError, ValueError):
        return False
    return False

live, animated = st.tabs(["Run a scenario", "Animated replay"])

with live:
    c1, c2, c3 = st.columns(3)
    seed = c1.number_input("Seed", 0, 2**31 - 1, 21, help="Used when 'New random map each run' is unticked. Same seed + settings = same map.")
    randomize = c1.checkbox("New random map each run", value=True, help="Generates a map that differs from the previous run. Untick to replay the Seed above.")
    condition = c2.selectbox("Condition", ["single_agent", "debate_no_verify", "robodebate"], index=2)
    backend = c3.selectbox("Tools", ["inprocess", "mcp", "stub"], index=0)
    with st.expander("Map settings"):
        m1, m2 = st.columns(2)
        size = m1.selectbox("Grid size (rows = cols)", [15, 20, 25, 30], index=1)
        density_pct = m2.slider("Obstacle density (%)", 1, 15, 5, help="Random obstacles on top of the built-in gated walls.")
    if st.button("Run", type="primary"):
        from agents.runner import build_llm, run_debate
        from agents.scenario_utils import ensure_scenario
        from agents.tool_client import make_tool_client
        from backend.scenario import make_scenario_id
        from demo.scenario_selection import generate_random_scenario

        density = density_pct / 100
        if randomize:
            picked = generate_random_scenario(st.session_state.get("last_grid"), rows=size, cols=size, density=density)
            sid = picked["scenario_id"]
            seed = picked["seed"]
        else:
            sid = make_scenario_id(int(seed), size, size, density)
        st.info(f"Scenario {sid}  (seed {int(seed)}, {size}x{size}, {density_pct}% obstacles - untick the box and enter seed {int(seed)} to reproduce this map)")
        try:
            with st.spinner("Running..."), make_tool_client(backend) as tools:
                result = run_debate(sid, condition, config=config.with_overrides(tool_backend=backend), llm=build_llm(config), tools=tools)
                scenario = ensure_scenario(tools, sid)
                st.session_state["last_grid"] = scenario["grid"]  # so the next random map cannot repeat this one
                if result.log_path and "debate" in Path(result.log_path).name and animatable(result.log_path):
                    st.session_state["anim_pick"] = result.log_path  # keep the replay tab on the run just shown
                verify = tools.call("get_result", {"result_id": result.final_verify_ref}) if result.final_verify_ref else {}
                astar = tools.call("plan_astar", {"scenario_id": sid})
        except NotImplementedError as exc:
            st.warning(str(exc))
        except Exception as exc:  # noqa: BLE001
            if type(exc).__name__ == "AuthenticationError":
                st.error(f"The LLM provider rejected the API key (401). Provider: {urlparse(config.base_url).netloc}, model: {config.model}. "
                         "Check LLM_API_KEY / LLM_BASE_URL in .env and in your shell environment (real environment variables override .env), then restart Streamlit.")
            else:
                raise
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
                if result.log_path:
                    st.markdown(render_transcript(read_log(result.log_path)))
                else:
                    st.info("Run logging is disabled; no transcript was saved.")

with animated:
    import streamlit.components.v1 as components

    from demo.replay import build_replay, render_html

    logs = sorted((p for p in Path(config.log_dir).glob(DEBATE_LOG_GLOB) if animatable(p)),
                  key=lambda f: f.stat().st_mtime, reverse=True)
    if not logs:
        st.info("No animatable saved debate runs yet. A run can be replayed once it reaches the judge verdict.")
    else:
        pick = st.selectbox("Saved debate", logs, format_func=lambda p: p.stem, key="anim_pick")
        try:
            components.html(render_html(build_replay(pick)), height=1500, scrolling=True)
        except (StopIteration, KeyError, ValueError) as exc:
            st.warning(f"Cannot animate this log (incomplete run?): {exc!r}")
