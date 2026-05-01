"""
MindSentinel — Complete End-to-End Pipeline
Run: python pipeline.py

This is the full LangGraph multi-agent pipeline.
Before running, ensure AMD cloud LLM server is running (see references/amd_setup.md).
"""

from typing import TypedDict, Optional, List
from datetime import datetime
from langgraph.graph import StateGraph, END
from langgraph.checkpoint.sqlite import SqliteSaver
import sqlite3
import json
import re
import numpy as np
import hashlib

# ─── State Schema ────────────────────────────────────────────────────────────

class MindSentinelState(TypedDict):
    user_id: str
    session_id: str
    raw_input: str
    timestamp: str
    language: str
    emotions: dict
    cognitive_distortions: List[str]
    linguistic_features: dict
    anhedonia_score: float
    social_withdrawal_score: float
    baseline_exists: bool
    drift_score: float
    drift_direction: str
    anomaly_detected: bool
    phq9_proxy_score: int
    gad7_proxy_score: int
    risk_level: str
    dsm5_flags: List[str]
    route_to_crisis: bool
    route_to_intervention: bool
    cbt_tasks: List[dict]
    response_message: str
    crisis_triggered: bool
    helpline_shown: bool
    trusted_contact_alerted: bool
    trajectory_30d: List[float]
    weekly_summary: str
    exam_readiness: float


# ─── Database Setup ───────────────────────────────────────────────────────────

def init_db(db_path: str = "mindsentinel.db"):
    conn = sqlite3.connect(db_path)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS user_signals (
            user_id TEXT,
            timestamp TEXT,
            sadness_score REAL,
            anhedonia_score REAL,
            social_withdrawal REAL,
            negation_count INTEGER,
            distortion_count INTEGER
        )
    """)
    conn.commit()
    conn.close()


# ─── Agent 1: Crisis Check ───────────────────────────────────────────────────

CRISIS_KEYWORDS = [
    "suicide", "suicidal", "kill myself", "end my life", "end it all",
    "don't want to live", "want to die", "harm myself", "self-harm",
    "no reason to live", "better off dead", "can't go on", "giving up on life",
    "not worth living"
]

def crisis_check_node(state: MindSentinelState) -> dict:
    text_lower = state["raw_input"].lower()
    crisis_detected = any(kw in text_lower for kw in CRISIS_KEYWORDS)
    return {
        "route_to_crisis": crisis_detected,
        "crisis_triggered": crisis_detected
    }


# ─── Agent 2: Signal Extraction ──────────────────────────────────────────────

from agents.signal_extraction import signal_extraction_node



# ─── Agent 3: Baseline & Drift ───────────────────────────────────────────────

from agents.baseline_drift import baseline_drift_node


# ─── Agent 4: Clinical Pattern ───────────────────────────────────────────────

from agents.clinical_pattern import clinical_pattern_node


# ─── Agent 5: Intervention ───────────────────────────────────────────────────

from agents.intervention import intervention_node


# ─── Agent 6: Crisis Escalation ──────────────────────────────────────────────

from agents.crisis_escalation import crisis_escalation_node


# ─── Agent 7: Longitudinal Memory ────────────────────────────────────────────

from agents.longitudinal_memory import longitudinal_memory_node



# ─── Pipeline Builder ─────────────────────────────────────────────────────────

def route_after_crisis(state: MindSentinelState) -> str:
    return "crisis" if state["route_to_crisis"] else "continue"

def route_after_clinical(state: MindSentinelState) -> str:
    return "crisis" if state["risk_level"] == "crisis" else "intervention"

def build_pipeline(db_path: str = "mindsentinel.db"):
    init_db(db_path)
    
    # Keep connection open for the checkpointer
    conn = sqlite3.connect(db_path, check_same_thread=False)
    memory = SqliteSaver(conn)
    
    graph = StateGraph(MindSentinelState)
    graph.add_node("crisis_check", crisis_check_node)
    graph.add_node("signal_extraction", signal_extraction_node)
    graph.add_node("baseline_drift", baseline_drift_node)
    graph.add_node("clinical_pattern", clinical_pattern_node)
    graph.add_node("intervention", intervention_node)
    graph.add_node("crisis_escalation", crisis_escalation_node)
    graph.add_node("longitudinal_memory", longitudinal_memory_node)
    
    graph.set_entry_point("crisis_check")
    graph.add_conditional_edges("crisis_check", route_after_crisis, {
        "crisis": "crisis_escalation",
        "continue": "signal_extraction"
    })
    graph.add_edge("signal_extraction", "baseline_drift")
    graph.add_edge("baseline_drift", "clinical_pattern")
    graph.add_conditional_edges("clinical_pattern", route_after_clinical, {
        "crisis": "crisis_escalation",
        "intervention": "intervention"
    })
    graph.add_edge("intervention", "longitudinal_memory")
    graph.add_edge("crisis_escalation", "longitudinal_memory")
    graph.add_edge("longitudinal_memory", END)
    
    return graph.compile(checkpointer=memory)


# ─── CLI Runner ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import hashlib
    
    pipeline = build_pipeline()
    print("🧠 MindSentinel Pipeline Ready\n")
    
    session_id = "test-session-001"
    user_id = hashlib.sha256(session_id.encode()).hexdigest()[:16]
    
    test_input = input("Enter journal entry (or press Enter for test input): ").strip()
    if not test_input:
        test_input = "I haven't really enjoyed anything in weeks. Cancelled plans with friends again. Can't sleep. Feel like everything is pointless. What's the point of trying anymore?"
        print(f"Using test input: {test_input}\n")
    
    state = MindSentinelState(
        user_id=user_id, session_id=session_id,
        raw_input=test_input, timestamp=datetime.now().isoformat(),
        language="en", emotions={}, cognitive_distortions=[],
        linguistic_features={}, anhedonia_score=0.0, social_withdrawal_score=0.0,
        baseline_exists=False, drift_score=0.0, drift_direction="stable", anomaly_detected=False,
        phq9_proxy_score=0, gad7_proxy_score=0, risk_level="low", dsm5_flags=[],
        route_to_crisis=False, route_to_intervention=True,
        cbt_tasks=[], response_message="", crisis_triggered=False,
        helpline_shown=False, trusted_contact_alerted=False,
        trajectory_30d=[], weekly_summary="", exam_readiness=0.0
    )
    
    config = {"configurable": {"thread_id": session_id}}
    result = pipeline.invoke(state, config)
    
    print("\n" + "="*60)
    print("📊 SIGNAL ANALYSIS")
    print(f"  Emotions: {result['emotions']}")
    print(f"  Distortions: {result['cognitive_distortions']}")
    print(f"  Anhedonia: {result['anhedonia_score']:.2f} | Withdrawal: {result['social_withdrawal_score']:.2f}")
    print(f"  Drift: {result['drift_score']:+.2f}σ ({result['drift_direction']})")
    print(f"  PHQ-9 Proxy: {result['phq9_proxy_score']}/27 | Risk: {result['risk_level'].upper()}")
    print(f"  DSM-5 Flags: {result['dsm5_flags']}")
    print("\n💙 MINDSENTINEL RESPONSE")
    print(result['response_message'])
    if result['cbt_tasks']:
        print("\n📋 SUGGESTED ACTIVITIES:")
        for task in result['cbt_tasks']:
            print(f"  • {task['task']} ({task['duration']}): {task['instruction']}")
    print("\n📈 WEEKLY SUMMARY")
    print(result['weekly_summary'])
    print("="*60)
