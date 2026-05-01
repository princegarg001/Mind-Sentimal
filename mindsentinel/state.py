from typing import TypedDict, Optional, List
from datetime import datetime

class MindSentinelState(TypedDict):
    # Input
    user_id: str
    session_id: str
    raw_input: str
    timestamp: datetime
    language: str

    # Signal Extraction Agent outputs
    emotions: dict           # {emotion: score} e.g. {"sadness": 0.82}
    cognitive_distortions: List[str]  # e.g. ["catastrophizing", "black_white"]
    linguistic_features: dict  # sentence_length, pronoun_ratio, negation_count
    anhedonia_score: float
    social_withdrawal_score: float

    # Baseline & Drift Agent outputs
    baseline_exists: bool
    drift_score: float       # std deviations from personal baseline
    drift_direction: str     # "deteriorating" | "improving" | "stable"
    anomaly_detected: bool

    # Clinical Pattern Agent outputs
    phq9_proxy_score: int    # 0-27
    gad7_proxy_score: int    # 0-21
    risk_level: str          # "low" | "moderate" | "high" | "crisis"
    dsm5_flags: List[str]    # matched DSM-5 criteria codes

    # Routing
    route_to_crisis: bool
    route_to_intervention: bool

    # Intervention Agent outputs
    cbt_tasks: List[dict]
    response_message: str

    # Crisis Agent outputs
    crisis_triggered: bool
    helpline_shown: bool
    trusted_contact_alerted: bool

    # Longitudinal Agent outputs
    trajectory_30d: List[float]
    weekly_summary: str
    exam_readiness: float    # 0-1 score for "mental wellness readiness"
