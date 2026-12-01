"""Small helpers for reading the debate state (owned by B). No third-party imports."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

AGENTS = ("efficiency", "safety")
OTHER = {"efficiency": "safety", "safety": "efficiency"}


def latest_proposals(state: dict) -> dict:
    """Latest proposal per agent (later entries win: revisions and verified copies are appended)."""
    out: dict = {}
    for p in state.get("proposals", []):
        out[p["agent"]] = p
    return out


def critiques_against(state: dict, agent: str, rnd: Optional[int] = None) -> list:
    rnd = state.get("round", 0) if rnd is None else rnd
    return [c for c in state.get("critiques", []) if c["target"] == agent and c["round"] == rnd]


def gate_entry_for(state: dict, critique: dict) -> Optional[dict]:
    for g in reversed(state.get("gate_results", [])):
        if (g["author"], g["target"], g["round"]) == (critique["author"], critique["target"], critique["round"]):
            return g
    return None


def last_verification(state: dict) -> Optional[dict]:
    v = state.get("verifications", [])
    return v[-1] if v else None


def load_rubric(path: Optional[str] = None) -> dict:
    path = Path(path) if path else Path(__file__).with_name("rubric.json")
    rubric = json.loads(path.read_text(encoding="utf-8"))
    weights = [c["weight"] for c in rubric["criteria"].values()]
    if abs(sum(weights) - 1.0) > 1e-6:
        raise ValueError(f"rubric weights must sum to 1.0, got {sum(weights)}")
    return rubric
