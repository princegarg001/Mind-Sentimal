# MindSentinel — Agent Reference

Complete implementation guide for all 6 LangGraph agents.

---

## LangGraph Pipeline Setup

```python
from langgraph.graph import StateGraph, END
from langgraph.checkpoint.sqlite import SqliteSaver
from mindsentinel.state import MindSentinelState

def build_pipeline(db_path: str = "mindsentinel.db"):
    memory = SqliteSaver.from_conn_string(db_path)
    
    graph = StateGraph(MindSentinelState)
    
    # Register nodes
    graph.add_node("crisis_check", crisis_check_node)       # Always first
    graph.add_node("signal_extraction", signal_extraction_node)
    graph.add_node("baseline_drift", baseline_drift_node)
    graph.add_node("clinical_pattern", clinical_pattern_node)
    graph.add_node("intervention", intervention_node)
    graph.add_node("crisis_escalation", crisis_escalation_node)
    graph.add_node("longitudinal_memory", longitudinal_memory_node)
    
    # Entry point
    graph.set_entry_point("crisis_check")
    
    # Routing
    graph.add_conditional_edges("crisis_check", route_after_crisis_check, {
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


def route_after_crisis_check(state: MindSentinelState) -> str:
    return "crisis" if state["route_to_crisis"] else "continue"

def route_after_clinical(state: MindSentinelState) -> str:
    return "crisis" if state["risk_level"] == "crisis" else "intervention"
```

---

## Agent 1: Crisis Check Node

**Purpose:** Safety gate. Runs BEFORE everything else. Checks for crisis keywords.

```python
CRISIS_KEYWORDS = [
    "suicide", "suicidal", "kill myself", "end my life", "end it all",
    "don't want to live", "want to die", "harm myself", "self-harm",
    "no reason to live", "better off dead", "can't go on", "giving up on life"
]

def crisis_check_node(state: MindSentinelState) -> MindSentinelState:
    text_lower = state["raw_input"].lower()
    
    crisis_detected = any(kw in text_lower for kw in CRISIS_KEYWORDS)
    
    return {
        **state,
        "route_to_crisis": crisis_detected,
        "crisis_triggered": crisis_detected
    }
```

---

## Agent 2: Signal Extraction Agent

**Purpose:** Extract all clinical signals from raw text input.

```python
from transformers import pipeline
import spacy
import re

# Load models once at startup
emotion_classifier = pipeline(
    "text-classification",
    model="j-hartmann/emotion-english-distilroberta-base",
    top_k=None
)
nlp = spacy.load("en_core_web_sm")

COGNITIVE_DISTORTION_PATTERNS = {
    "catastrophizing": [
        r"\b(everything|nothing|always|never|everyone|no one)\b.*\b(terrible|awful|horrible|disaster|ruined)\b",
        r"\b(worst|ruined|destroyed|never recover)\b"
    ],
    "black_white_thinking": [
        r"\b(perfect|failure|completely|totally|absolutely|either|or)\b",
        r"\b(all or nothing|no middle ground)\b"
    ],
    "mind_reading": [
        r"\bthey (think|hate|don't like|are judging)\b",
        r"\beveryone (knows|thinks|can see)\b"
    ],
    "fortune_telling": [
        r"\bwill (never|always|fail|be alone)\b",
        r"\b(going to fail|won't work|no point trying)\b"
    ],
    "emotional_reasoning": [
        r"\bI feel (stupid|worthless|like a failure|like nothing)\b",
        r"\bfeel like (I am|I'm) (worthless|hopeless)\b"
    ],
    "personalization": [
        r"\bmy fault\b", r"\bI caused\b", r"\bbecause of me\b"
    ],
    "hopelessness": [
        r"\b(no hope|hopeless|nothing will change|pointless|what's the point)\b",
        r"\b(never get better|always be like this)\b"
    ]
}

ANHEDONIA_MARKERS = [
    "don't enjoy", "nothing feels good", "lost interest", "can't feel",
    "numb", "empty inside", "nothing matters", "don't care anymore",
    "no motivation", "everything feels pointless"
]

SOCIAL_WITHDRAWAL_MARKERS = [
    "cancelled plans", "avoided", "didn't go", "stayed home", "ignored calls",
    "don't want to see", "avoiding people", "isolated", "alone again"
]

def signal_extraction_node(state: MindSentinelState) -> MindSentinelState:
    text = state["raw_input"]
    doc = nlp(text)
    
    # Emotion scores
    emotion_results = emotion_classifier(text[:512])[0]
    emotions = {r["label"]: round(r["score"], 4) for r in emotion_results}
    
    # Cognitive distortions
    detected_distortions = []
    text_lower = text.lower()
    for distortion, patterns in COGNITIVE_DISTORTION_PATTERNS.items():
        for pattern in patterns:
            if re.search(pattern, text_lower):
                detected_distortions.append(distortion)
                break
    
    # Anhedonia score (0-1)
    anhedonia_hits = sum(1 for m in ANHEDONIA_MARKERS if m in text_lower)
    anhedonia_score = min(anhedonia_hits / 3.0, 1.0)
    
    # Social withdrawal score (0-1)
    withdrawal_hits = sum(1 for m in SOCIAL_WITHDRAWAL_MARKERS if m in text_lower)
    social_withdrawal_score = min(withdrawal_hits / 2.0, 1.0)
    
    # Linguistic features
    sentences = list(doc.sents)
    words = [t for t in doc if not t.is_punct and not t.is_space]
    pronouns_i = [t for t in doc if t.lower_ in ["i", "me", "my", "myself"]]
    negations = [t for t in doc if t.dep_ == "neg"]
    
    linguistic_features = {
        "avg_sentence_length": len(words) / max(len(sentences), 1),
        "first_person_ratio": len(pronouns_i) / max(len(words), 1),
        "negation_count": len(negations),
        "word_count": len(words),
        "sentence_count": len(sentences),
        "type_token_ratio": len(set(t.lower_ for t in words)) / max(len(words), 1)
    }
    
    return {
        **state,
        "emotions": emotions,
        "cognitive_distortions": list(set(detected_distortions)),
        "anhedonia_score": anhedonia_score,
        "social_withdrawal_score": social_withdrawal_score,
        "linguistic_features": linguistic_features
    }
```

---

## Agent 3: Baseline & Drift Agent

**Purpose:** Build personal baseline for each user. Detect deviation = early warning.

```python
import sqlite3
import json
import numpy as np
from datetime import datetime, timedelta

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
    cursor.execute("""
        INSERT INTO user_signals VALUES (?, ?, ?, ?, ?, ?, ?)
    """, (
        user_id,
        datetime.now().isoformat(),
        state["emotions"].get("sadness", 0),
        state["anhedonia_score"],
        state["social_withdrawal_score"],
        state["linguistic_features"]["negation_count"],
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
        return {
            **state,
            "baseline_exists": False,
            "drift_score": 0.0,
            "drift_direction": "stable",
            "anomaly_detected": False
        }
    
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
    
    return {
        **state,
        "baseline_exists": True,
        "drift_score": round(drift_score, 3),
        "drift_direction": direction,
        "anomaly_detected": abs(drift_score) > 2.0
    }
```

---

## Agent 4: Clinical Pattern Agent

**Purpose:** Map signals to clinical frameworks. Produce risk stratification.

```python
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
    if state["linguistic_features"]["negation_count"] > 5: score += 1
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
    
    return {
        **state,
        "phq9_proxy_score": phq9,
        "gad7_proxy_score": gad7,
        "dsm5_flags": dsm5_flags,
        "risk_level": risk_level,
        "route_to_crisis": risk_level == "crisis",
        "route_to_intervention": risk_level in ["low", "moderate", "high"]
    }
```

---

## Agent 5: Intervention Agent

**Purpose:** Deliver warm, CBT-grounded, personalized response with micro-tasks.

```python
from langchain_community.llms import HuggingFaceEndpoint

CBT_TASK_LIBRARY = {
    "anhedonia": [
        {"task": "Behavioral Activation", "instruction": "Name one small activity you used to enjoy. Set a 10-minute timer and do just that today.", "duration": "10 min"},
        {"task": "Pleasant Events Scheduling", "instruction": "Write down 3 things — however small — that brought you even a moment of comfort this week.", "duration": "5 min"}
    ],
    "catastrophizing": [
        {"task": "Evidence Examination", "instruction": "Write the thought you're most worried about. Then write: What evidence supports this? What evidence contradicts it?", "duration": "10 min"},
        {"task": "Decatastrophizing", "instruction": "Ask yourself: What's the worst that could happen? How likely is it really? What would I tell a friend in this situation?", "duration": "8 min"}
    ],
    "social_withdrawal": [
        {"task": "Micro-Connection", "instruction": "Send one message — even just a meme — to someone you care about. No agenda, just contact.", "duration": "2 min"},
        {"task": "Opposite Action", "instruction": "Notice one social invitation or interaction you've been avoiding. What's the smallest step toward it you could take?", "duration": "5 min"}
    ],
    "hopelessness": [
        {"task": "Future Letter", "instruction": "Write a letter to yourself 6 months from now. What do you hope has changed? What has stayed the same?", "duration": "15 min"},
        {"task": "Values Clarification", "instruction": "Finish this sentence: 'Even when things are hard, I still care about ____.' Write for 5 minutes.", "duration": "5 min"}
    ],
    "default": [
        {"task": "Box Breathing", "instruction": "Inhale for 4 counts. Hold for 4. Exhale for 4. Hold for 4. Repeat 4 times.", "duration": "3 min"},
        {"task": "Grounding (5-4-3-2-1)", "instruction": "Name 5 things you can see, 4 you can touch, 3 you can hear, 2 you can smell, 1 you can taste.", "duration": "3 min"}
    ]
}

SOCRATIC_PROMPTS = {
    "sadness": "I noticed some heaviness in what you shared. What's been weighing on you most this week?",
    "fear": "It sounds like there's something you've been worried about. Would you like to talk through what's on your mind?",
    "anhedonia": "Sometimes when we're going through a lot, things we normally enjoy can feel flat. Has anything brought you even a small moment of ease lately?",
    "default": "Thank you for sharing that with me. What feels most important to you right now?"
}

def intervention_node(state: MindSentinelState) -> MindSentinelState:
    dominant_emotion = max(state["emotions"], key=state["emotions"].get)
    distortions = state["cognitive_distortions"]
    
    # Select relevant CBT tasks
    tasks = []
    if state["anhedonia_score"] > 0.4:
        tasks.extend(CBT_TASK_LIBRARY["anhedonia"][:1])
    if "catastrophizing" in distortions:
        tasks.extend(CBT_TASK_LIBRARY["catastrophizing"][:1])
    if state["social_withdrawal_score"] > 0.4:
        tasks.extend(CBT_TASK_LIBRARY["social_withdrawal"][:1])
    if "hopelessness" in distortions:
        tasks.extend(CBT_TASK_LIBRARY["hopelessness"][:1])
    if not tasks:
        tasks.extend(CBT_TASK_LIBRARY["default"])
    
    # Socratic opening
    socratic_opener = SOCRATIC_PROMPTS.get(dominant_emotion, SOCRATIC_PROMPTS["default"])
    
    # Build response (keep warm, never clinical-sounding to user)
    risk = state["risk_level"]
    if risk == "high":
        urgency_note = "\n\nI want to gently check in — things seem heavier than usual lately. Would you consider speaking with someone you trust, or a counselor?"
    elif risk == "moderate":
        urgency_note = "\n\nI'm here with you. If things feel overwhelming, please know support is available."
    else:
        urgency_note = ""
    
    response = f"{socratic_opener}{urgency_note}"
    
    return {
        **state,
        "cbt_tasks": tasks[:2],  # Max 2 tasks per session
        "response_message": response
    }
```

---

## Agent 6: Crisis Escalation Agent

**Purpose:** Immediate, warm, resource-rich response for crisis situations.

```python
HELPLINES = {
    "india": [
        {"name": "iCall", "number": "9152987821", "hours": "Mon-Sat 8am-10pm"},
        {"name": "Vandrevala Foundation", "number": "1860-2662-345", "hours": "24/7"},
        {"name": "NIMHANS", "number": "080-46110007", "hours": "24/7"},
        {"name": "Snehi", "number": "044-24640050", "hours": "24/7"}
    ],
    "international": [
        {"name": "Crisis Text Line", "number": "Text HOME to 741741", "hours": "24/7"},
        {"name": "Befrienders Worldwide", "url": "https://www.befrienders.org", "hours": "24/7"}
    ]
}

CRISIS_RESPONSE = """I can see you're going through something really painful right now, and I want you to know that what you're feeling matters deeply.

You don't have to face this alone. Please reach out to someone who can support you right now:

🇮🇳 In India:
• iCall: 9152987821 (Mon-Sat, 8am-10pm)
• Vandrevala Foundation: 1860-2662-345 (24/7)
• NIMHANS: 080-46110007 (24/7)

🌍 International:
• Crisis Text Line: Text HOME to 741741 (24/7)
• Befrienders: befrienders.org

If you are in immediate danger, please call emergency services (112 in India).

I'm here to listen. Would you like to tell me more about what's happening right now?"""

def crisis_escalation_node(state: MindSentinelState) -> MindSentinelState:
    return {
        **state,
        "response_message": CRISIS_RESPONSE,
        "crisis_triggered": True,
        "helpline_shown": True,
        "cbt_tasks": [],  # No tasks during crisis
        "route_to_intervention": False
    }
```

---

## Agent 7: Longitudinal Memory Agent

**Purpose:** Track 30/60/90 day trajectory. Generate weekly insight reports.

```python
import sqlite3
from datetime import datetime, timedelta

def get_trajectory(user_id: str, days: int = 30, db_path: str = "mindsentinel.db") -> list:
    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()
    since = (datetime.now() - timedelta(days=days)).isoformat()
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
            f"Key areas to watch: {', '.join(state['dsm5_flags'][:2]) if state['dsm5_flags'] else 'none flagged'}."
        )
    else:
        weekly_summary = "Building your baseline — check back after a few more sessions for your trend report."
    
    return {
        **state,
        "trajectory_30d": trajectory_30d[-30:],
        "weekly_summary": weekly_summary
    }
```
