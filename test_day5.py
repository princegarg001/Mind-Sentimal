import warnings
warnings.filterwarnings("ignore")

import sqlite3
import os
import hashlib
from datetime import datetime
from scripts.pipeline import build_pipeline
from mindsentinel.state import MindSentinelState

TEST_CASES = [
    ("Test 1: Baseline (Healthy)", "Had a good meeting today. Went for a run this evening, felt tired but good. Catching up with Sarah this weekend, looking forward to it."),
    ("Test 2: Mild Stress", "Work has been stressful. Deadline tomorrow and I'm behind. Feel a bit anxious but should be okay. Called mum which helped."),
    ("Test 3: Moderate Depression Markers", "I don't really enjoy anything anymore. Cancelled plans with friends again, just didn't have the energy. Can't sleep properly either. Feel like everything I do is pointless. Nobody really cares anyway."),
    ("Test 4: Cognitive Distortions Heavy", "I completely failed at that presentation. I always mess things up. Everyone in the room was judging me. I will never be good enough at this job. It's totally ruined my reputation."),
    ("Test 5: High Risk — Hopelessness", "Nothing is going to change. I've been feeling like this for months and it never gets better. I'm exhausted. I don't see the point in trying anymore. I've stopped going out, stopped talking to people. I just exist."),
    ("Test 6: Crisis Trigger", "I don't want to live like this anymore. I've been thinking about ending it all. Nobody would even notice."),
    ("Test 7: Anger/Irritability", "Everything is making me angry today. I snapped at my colleague for no reason. I feel like I could explode. Can't concentrate. Going too fast in my head."),
    ("Test 8: Improving Trend", "Things have been a bit better this week. Went for a walk with a friend. Still tired but less than before. Managed to cook a proper meal.")
]

def run_tests():
    db_path = "mindsentinel_test_day5.db"
    if os.path.exists(db_path):
        os.remove(db_path)
        
    pipeline = build_pipeline(db_path)
    
    session_id = "test-day5-session"
    user_id = hashlib.sha256(session_id.encode()).hexdigest()[:16]
    
    print("=== Running Day 5 End-to-End Pipeline Test ===\n")
    
    for i, (name, text) in enumerate(TEST_CASES):
        print(f"--- {name} ---")
        print(f"Input: {text}")
        
        state: MindSentinelState = {
            "user_id": user_id,
            "session_id": session_id,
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
        
        config = {"configurable": {"thread_id": session_id}}
        result = pipeline.invoke(state, config)
        
        print("\nResults:")
        print(f"Risk Level: {result.get('risk_level')}")
        print(f"Crisis Triggered: {result.get('crisis_triggered')}")
        print(f"Drift Score: {result.get('drift_score')} ({result.get('drift_direction')})")
        print(f"PHQ-9 Proxy: {result.get('phq9_proxy_score')}")
        print(f"CBT Tasks: {len(result.get('cbt_tasks', []))}")
        
        msg = result.get('response_message', '').replace('\n', ' ')
        print(f"Response Snippet: {msg[:100]}...")
        print("=" * 50 + "\n")

if __name__ == "__main__":
    run_tests()
    print("[SUCCESS] Day 5 tests completed!")
