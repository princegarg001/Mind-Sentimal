import sqlite3
from datetime import datetime, timedelta
from mindsentinel.state import MindSentinelState

def get_trajectory(user_id: str, days: int = 30, db_path: str = "mindsentinel.db") -> list:
    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()
    since = (datetime.now() - timedelta(days=days)).isoformat()
    
    # Ensure table exists before querying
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
        SELECT timestamp, sadness_score, anhedonia_score, social_withdrawal
        FROM user_signals WHERE user_id = ? AND timestamp > ?
        ORDER BY timestamp ASC
    """, (user_id, since))
    rows = cursor.fetchall()
    conn.close()
    return rows

def longitudinal_memory_node(state: MindSentinelState) -> MindSentinelState:
    user_id = state["user_id"]
    trajectory_data = get_trajectory(user_id, days=30)
    
    # Composite wellness score per data point (inverse of distress)
    trajectory_30d = []
    for row in trajectory_data:
        _, sadness, anhedonia, withdrawal = row
        distress = (sadness + anhedonia + withdrawal) / 3
        wellness = round(1 - distress, 3)
        trajectory_30d.append(wellness)
    
    # Weekly summary
    if len(trajectory_30d) >= 7:
        recent_avg = sum(trajectory_30d[-7:]) / 7
        older_avg = sum(trajectory_30d[:-7]) / max(len(trajectory_30d[:-7]), 1)
        
        if recent_avg > older_avg + 0.1:
            trend = "improving"
        elif recent_avg < older_avg - 0.1:
            trend = "declining"
        else:
            trend = "stable"
        
        weekly_summary = (
            f"Over the past week, your wellness signals have been {trend}. "
            f"Average wellness score: {recent_avg:.2f}/1.0. "
            f"Key areas to watch: {', '.join(state['dsm5_flags'][:2]) if state.get('dsm5_flags') else 'none flagged'}."
        )
    else:
        weekly_summary = "Building your baseline — check back after a few more sessions for your trend report."
    
    state.update({
        "trajectory_30d": trajectory_30d[-30:],
        "weekly_summary": weekly_summary,
        "exam_readiness": round(sum(trajectory_30d[-7:]) / max(len(trajectory_30d[-7:]), 1), 3) if trajectory_30d else 0.0
    })
    return state
