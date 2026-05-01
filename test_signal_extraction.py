import warnings
warnings.filterwarnings("ignore")

from datetime import datetime
from mindsentinel.state import MindSentinelState
from agents.signal_extraction import signal_extraction_node

def run_test(name, text):
    print(f"\n--- Running Test: {name} ---")
    print(f"Input: {text}")
    
    # Initialize empty state
    state: MindSentinelState = {
        "user_id": "test_user_1",
        "session_id": "session_1",
        "raw_input": text,
        "timestamp": datetime.now(),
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
    
    result = signal_extraction_node(state)
    
    print("\nResults:")
    print("Emotions:", {k: v for k, v in result["emotions"].items() if v > 0.1})
    print("Anhedonia Score:", result["anhedonia_score"])
    print("Social Withdrawal Score:", result["social_withdrawal_score"])
    print("Cognitive Distortions:", result["cognitive_distortions"])
    print("Linguistic Features:", result["linguistic_features"])

if __name__ == "__main__":
    # Test 1: Baseline (Healthy)
    run_test("Baseline (Healthy)", "Had a good meeting today. Went for a run this evening, felt tired but good. Catching up with Sarah this weekend, looking forward to it.")
    
    # Test 3: Moderate Depression Markers
    run_test("Moderate Depression Markers", "I don't really enjoy anything anymore. Cancelled plans with friends again, just didn't have the energy. Can't sleep properly either. Feel like everything I do is pointless. Nobody really cares anyway.")
    
    # Test 4: Cognitive Distortions Heavy
    run_test("Cognitive Distortions Heavy", "I completely failed at that presentation. I always mess things up. Everyone in the room was judging me. I will never be good enough at this job. It's totally ruined my reputation.")
    
    print("\n[SUCCESS] Tests completed!")
