import sqlite3
import json
import numpy as np
from datetime import datetime, timedelta
from mindsentinel.state import MindSentinelState

def get_user_history(user_id: str, days: int = 30, db_path: str = "mindsentinel.db"):
    """Fetch last N days of signal data for a user."""
    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()
    
    cursor.execute("""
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
    
    since = (datetime.now() - timedelta(days=days)).isoformat()
    cursor.execute("""
        SELECT * FROM user_signals 
        WHERE user_id = ? AND timestamp > ?
        ORDER BY timestamp DESC
    """, (user_id, since))
    
    rows = cursor.fetchall()
    conn.close()
    return rows

def save_user_signals(user_id: str, state: MindSentinelState, db_path: str = "mindsentinel.db"):
    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()
    
    # Ensure table exists
    cursor.execute("""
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
    
    cursor.execute("""
        INSERT INTO user_signals VALUES (?, ?, ?, ?, ?, ?, ?)
    """, (
        user_id,
        datetime.now().isoformat(),
        state["emotions"].get("sadness", 0),
        state["anhedonia_score"],
        state["social_withdrawal_score"],
        state["linguistic_features"].get("negation_count", 0),
        len(state["cognitive_distortions"])
    ))
    conn.commit()
    conn.close()

def baseline_drift_node(state: MindSentinelState) -> MindSentinelState:
    user_id = state["user_id"]
    history = get_user_history(user_id)
    
    if len(history) < 5:
        # Not enough data for baseline yet
        save_user_signals(user_id, state)
        state.update({
            "baseline_exists": False,
            "drift_score": 0.0,
            "drift_direction": "stable",
            "anomaly_detected": False
        })
        return state
    
    # Build baseline from history
    sadness_history = [r[2] for r in history]
    anhedonia_history = [r[3] for r in history]
    withdrawal_history = [r[4] for r in history]
    
    baseline_mean = np.mean([
        np.mean(sadness_history),
        np.mean(anhedonia_history),
        np.mean(withdrawal_history)
    ])
    baseline_std = np.std([
        np.std(sadness_history) + 0.001,
        np.std(anhedonia_history) + 0.001,
        np.std(withdrawal_history) + 0.001
    ])
    
    # Current composite score
    current_score = np.mean([
        state["emotions"].get("sadness", 0),
        state["anhedonia_score"],
        state["social_withdrawal_score"]
    ])
    
    drift_score = (current_score - baseline_mean) / baseline_std
    
    if drift_score > 1.5:
        direction = "deteriorating"
    elif drift_score < -1.5:
        direction = "improving"
    else:
        direction = "stable"
    
    save_user_signals(user_id, state)
    
    state.update({
        "baseline_exists": True,
        "drift_score": round(float(drift_score), 3),
        "drift_direction": direction,
        "anomaly_detected": bool(abs(drift_score) > 2.0)
    })
    return state
