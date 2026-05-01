from mindsentinel.state import MindSentinelState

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
    state.update({
        "response_message": CRISIS_RESPONSE,
        "crisis_triggered": True,
        "helpline_shown": True,
        "cbt_tasks": [],  # No tasks during crisis
        "route_to_intervention": False
    })
    return state
