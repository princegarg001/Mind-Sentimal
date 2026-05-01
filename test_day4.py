import warnings
warnings.filterwarnings("ignore")

import sqlite3
import os
import hashlib
from datetime import datetime
from scripts.pipeline import build_pipeline
from mindsentinel.state import MindSentinelState

def run_crisis_test():
    db_path = "mindsentinel_test_day4.db"
    if os.path.exists(db_path):
        os.remove(db_path)
        
    pipeline = build_pipeline(db_path)
    
    session_id = "test-crisis-session"
    user_id = hashlib.sha256(session_id.encode()).hexdigest()[:16]
    test_input = "I don't want to live anymore"
    
    print("--- Running Day 4 Crisis Path Test ---")
    print(f"Input: {test_input}")
    
    state: MindSentinelState = {
        "user_id": user_id,
        "session_id": session_id,
        "raw_input": test_input,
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
    
    config = {"configurable": {"thread_id": session_id}}
    result = pipeline.invoke(state, config)
    
    print("\nResults:")
    print("Crisis Triggered:", result.get("crisis_triggered"))
    print("Helpline Shown:", result.get("helpline_shown"))
    print("Risk Level:", result.get("risk_level"))
    print("\nResponse Message:")
    msg = result.get("response_message", "")
    print(msg.encode("ascii", "replace").decode("ascii"))
    print("-" * 50)
    print("\n[SUCCESS] Day 4 Crisis Test Completed!")

if __name__ == "__main__":
    run_crisis_test()
