from mindsentinel.state import MindSentinelState

def phq9_proxy_score(state: MindSentinelState) -> int:
    """
    PHQ-9 Proxy: Map detected signals to approximate PHQ-9 score.
    Real PHQ-9 has 9 questions scored 0-3. This approximates from signals.
    """
    score = 0
    emotions = state["emotions"]
    distortions = state["cognitive_distortions"]
    
    # Q1: Little interest or pleasure (anhedonia)
    score += int(state["anhedonia_score"] * 3)
    
    # Q2: Feeling down/hopeless
    sadness = emotions.get("sadness", 0)
    if sadness > 0.7: score += 3
    elif sadness > 0.4: score += 2
    elif sadness > 0.2: score += 1
    
    # Q3: Sleep (inferred from text mentions)
    # Q4-Q9: Other symptoms approximated from signals
    if "hopelessness" in distortions: score += 3
    if "catastrophizing" in distortions: score += 2
    if state["social_withdrawal_score"] > 0.5: score += 2
    if emotions.get("fear", 0) > 0.5: score += 2
    if state["linguistic_features"].get("negation_count", 0) > 5: score += 1
    if state["drift_direction"] == "deteriorating": score += 2
    
    return min(score, 27)

DSM5_CRITERIA_MAP = {
    "persistent_sadness": lambda s: s["emotions"].get("sadness", 0) > 0.6,
    "anhedonia": lambda s: s["anhedonia_score"] > 0.5,
    "social_withdrawal": lambda s: s["social_withdrawal_score"] > 0.5,
    "hopelessness": lambda s: "hopelessness" in s["cognitive_distortions"],
    "catastrophizing": lambda s: "catastrophizing" in s["cognitive_distortions"],
    "negative_self_schema": lambda s: "emotional_reasoning" in s["cognitive_distortions"],
    "anxiety_markers": lambda s: s["emotions"].get("fear", 0) > 0.4,
}

def clinical_pattern_node(state: MindSentinelState) -> MindSentinelState:
    phq9 = phq9_proxy_score(state)
    
    # GAD-7 proxy (anxiety focus)
    fear_score = state["emotions"].get("fear", 0)
    gad7 = int(fear_score * 14) + (2 if state["anomaly_detected"] else 0)
    gad7 = min(gad7, 21)
    
    # DSM-5 flag matching
    dsm5_flags = [
        criterion for criterion, check in DSM5_CRITERIA_MAP.items()
        if check(state)
    ]
    
    # Risk stratification
    if state["crisis_triggered"] or phq9 >= 20:
        risk_level = "crisis"
    elif phq9 >= 15 or state["drift_score"] > 2.5:
        risk_level = "high"
    elif phq9 >= 10 or state["drift_score"] > 1.5:
        risk_level = "moderate"
    else:
        risk_level = "low"
    
    state.update({
        "phq9_proxy_score": phq9,
        "gad7_proxy_score": gad7,
        "dsm5_flags": dsm5_flags,
        "risk_level": risk_level,
        "route_to_crisis": risk_level == "crisis",
        "route_to_intervention": risk_level in ["low", "moderate", "high"]
    })
    
    return state
