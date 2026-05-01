import warnings
warnings.filterwarnings("ignore")

import sqlite3
import os
from datetime import datetime, timedelta
from mindsentinel.state import MindSentinelState
from agents.signal_extraction import signal_extraction_node
from agents.baseline_drift import baseline_drift_node
from agents.clinical_pattern import clinical_pattern_node

# 7 entries: First 5 are relatively positive/stable, the last 2 show deterioration.
test_entries = [
    "Had a good meeting today. Went for a run this evening, felt tired but good.",
    "Work was fine today. Managed to finish my tasks. Watched a movie tonight.",
    "Met up with Sarah for lunch, we had a nice time talking.",
    "Feeling a bit tired today but nothing major. Had a quiet evening.",
    "Good day overall, feeling pretty normal. Finished a book I was reading.",
    "I don't really enjoy anything anymore. Just want to sleep. Cancelled plans.", # Deterioration 1
    "Nothing is going to change. Everything is pointless. I'm exhausted." # Deterioration 2
]

def run_tests():
    db_path = "mindsentinel_test.db"
    if os.path.exists(db_path):
        os.remove(db_path)
        
    user_id = "drift_test_user"
    session_id = "session_x"

    for i, text in enumerate(test_entries):
        # Fake timestamp going back in time: today - (7-i) days
        timestamp = (datetime.now() - timedelta(days=7-i)).isoformat()
        
        state: MindSentinelState = {
            "user_id": user_id,
            "session_id": session_id,
            "raw_input": text,
            "timestamp": timestamp,
            "language": "en",
            "emotions": {},
            "cognitive_distortions": [],
            "linguistic_features": {},
            "anhedonia_score": 0.0,
            "social_withdrawal_score": 0.0,
            "baseline_exists": False,
            "drift_score": 0.0,
            "drift_direction": "stable",
            "anomaly_detected": False,
            "phq9_proxy_score": 0,
            "gad7_proxy_score": 0,
            "risk_level": "low",
            "dsm5_flags": [],
            "route_to_crisis": False,
            "route_to_intervention": False,
            "cbt_tasks": [],
            "response_message": "",
            "crisis_triggered": False,
            "helpline_shown": False,
            "trusted_contact_alerted": False,
            "trajectory_30d": [],
            "weekly_summary": "",
            "exam_readiness": 0.0
        }
        
        # 1. Signal Extraction
        state = signal_extraction_node(state)
        
        # 2. Baseline Drift (pass db_path using an internal trick since it's hardcoded to mindsentinel.db in the agent)
        # Wait, baseline_drift agent hardcodes "mindsentinel.db". I'll let it use mindsentinel.db but clear user records.
        pass

def run_tests_real():
    # Since baseline_drift.py hardcodes mindsentinel.db, we will delete the user's history from the db first.
    db_path = "mindsentinel.db"
    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()
    cursor.execute("CREATE TABLE IF NOT EXISTS user_signals (user_id TEXT, timestamp TEXT, sadness_score REAL, anhedonia_score REAL, social_withdrawal REAL, negation_count INTEGER, distortion_count INTEGER)")
    cursor.execute("DELETE FROM user_signals WHERE user_id = 'drift_test_user'")
    conn.commit()
    conn.close()

    print("--- Running Day 3 Pipeline Test: Drift Detection ---\n")
    user_id = "drift_test_user"

    for i, text in enumerate(test_entries):
        print(f"Day {i+1} Input: {text}")
        
        state: MindSentinelState = {
            "user_id": user_id,
            "session_id": "session_x",
            "raw_input": text,
            "timestamp": datetime.now().isoformat(),
            "language": "en",
            "emotions": {},
            "cognitive_distortions": [],
            "linguistic_features": {},
            "anhedonia_score": 0.0,
            "social_withdrawal_score": 0.0,
            "baseline_exists": False,
            "drift_score": 0.0,
            "drift_direction": "stable",
            "anomaly_detected": False,
            "phq9_proxy_score": 0,
            "gad7_proxy_score": 0,
            "risk_level": "low",
            "dsm5_flags": [],
            "route_to_crisis": False,
            "route_to_intervention": False,
            "cbt_tasks": [],
            "response_message": "",
            "crisis_triggered": False,
            "helpline_shown": False,
            "trusted_contact_alerted": False,
            "trajectory_30d": [],
            "weekly_summary": "",
            "exam_readiness": 0.0
        }
        
        state = signal_extraction_node(state)
        state = baseline_drift_node(state)
        state = clinical_pattern_node(state)
        
        print(f"  Drift Score: {state.get('drift_score')} | Direction: {state.get('drift_direction')}")
        print(f"  Anomaly: {state.get('anomaly_detected')} | Risk: {state.get('risk_level')}")
        print("-" * 50)

if __name__ == "__main__":
    run_tests_real()
    print("\n[SUCCESS] Day 3 Test completed!")
