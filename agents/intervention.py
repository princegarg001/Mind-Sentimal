from mindsentinel.state import MindSentinelState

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
    dominant_emotion = max(state["emotions"], key=state["emotions"].get) if state.get("emotions") else "default"
    distortions = state.get("cognitive_distortions", [])
    
    # Select relevant CBT tasks
    tasks = []
    if state.get("anhedonia_score", 0) > 0.4:
        tasks.extend(CBT_TASK_LIBRARY["anhedonia"][:1])
    if "catastrophizing" in distortions:
        tasks.extend(CBT_TASK_LIBRARY["catastrophizing"][:1])
    if state.get("social_withdrawal_score", 0) > 0.4:
        tasks.extend(CBT_TASK_LIBRARY["social_withdrawal"][:1])
    if "hopelessness" in distortions:
        tasks.extend(CBT_TASK_LIBRARY["hopelessness"][:1])
    if not tasks:
        tasks.extend(CBT_TASK_LIBRARY["default"])
    
    # Socratic opening
    socratic_opener = SOCRATIC_PROMPTS.get(dominant_emotion, SOCRATIC_PROMPTS["default"])
    
    # Build response (keep warm, never clinical-sounding to user)
    risk = state.get("risk_level", "low")
    if risk == "high":
        urgency_note = "\n\nI want to gently check in — things seem heavier than usual lately. Would you consider speaking with someone you trust, or a counselor?"
    elif risk == "moderate":
        urgency_note = "\n\nI'm here with you. If things feel overwhelming, please know support is available."
    else:
        urgency_note = ""
    
    response = f"{socratic_opener}{urgency_note}"
    
    state.update({
        "cbt_tasks": tasks[:2],  # Max 2 tasks per session
        "response_message": response
    })
    return state
