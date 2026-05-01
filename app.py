import gradio as gr
import sqlite3
import hashlib
from datetime import datetime
from scripts.pipeline import build_pipeline
from mindsentinel.state import MindSentinelState

# Initialize pipeline
pipeline = build_pipeline()

def generate_user_id(session_id: str) -> str:
    """Anonymized user ID from session."""
    return hashlib.sha256(session_id.encode()).hexdigest()[:16]

def format_cbt_tasks(tasks: list) -> str:
    if not tasks:
        return ""
    output = "\n\n<div style='background: rgba(6, 182, 212, 0.1); border-left: 4px solid #06b6d4; padding: 15px; border-radius: 0 10px 10px 0; margin-top: 20px;'>\n"
    output += "💙 **Small steps for today:**\n"
    for task in tasks:
        output += f"\n**{task['task']}** ({task['duration']})\n{task['instruction']}\n"
    output += "</div>"
    return output

def run_mindsentinel(user_input: str, session_state: dict) -> tuple:
    """Main pipeline runner called by Gradio."""
    
    if not user_input.strip():
        return "Please share something about how you're feeling today.", session_state, None, ""
    
    session_id = session_state.get("session_id", str(datetime.now().timestamp()))
    user_id = generate_user_id(session_id)
    
    # Build initial state
    state: MindSentinelState = {
        "user_id": user_id,
        "session_id": session_id,
        "raw_input": user_input,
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
        "route_to_intervention": True,
        "cbt_tasks": [],
        "response_message": "",
        "crisis_triggered": False,
        "helpline_shown": False,
        "trusted_contact_alerted": False,
        "trajectory_30d": [],
        "weekly_summary": "",
        "exam_readiness": 0.0
    }
    
    # Run pipeline
    config = {"configurable": {"thread_id": session_id}}
    final_state = pipeline.invoke(state, config)
    
    # Build response
    response = final_state.get("response_message", "")
    response += format_cbt_tasks(final_state.get("cbt_tasks", []))
    
    # Trajectory data for chart
    traj = final_state.get("trajectory_30d", [])
    chart_data = {"x": list(range(len(traj))), "y": traj} if traj else None
    
    # Insights panel
    risk = final_state.get("risk_level", "low")
    risk_emoji = {"low": "🟢", "moderate": "🟡", "high": "🟠", "crisis": "🔴"}.get(risk, "⚪")
    
    insights = f"""
### **Wellness Signals** {risk_emoji}
- **Mood drift:** {final_state.get('drift_direction', 'stable').title()} ({final_state.get('drift_score', 0):+.2f} σ)
- **Risk level:** {risk.title()}
- **Weekly trend:** {final_state.get('weekly_summary', 'Building your baseline...')}

*These are behavioral signals analyzed by our AI agents, not clinical diagnoses.*
    """.strip()
    
    # Update session state
    session_state["session_id"] = session_id
    
    return response, session_state, chart_data, insights

# ─── Custom CSS (World Class UI) ────────────────────────────────────────────

CUSTOM_CSS = """
@import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;500;600;700&family=Inter:wght@300;400;500;600&display=swap');

:root {
  --primary: #6366f1;
  --secondary: #06b6d4;
  --bg-dark: #0f172a;
  --card-bg: rgba(30, 41, 59, 0.4);
  --text-light: #f8fafc;
  --glow: 0 0 30px rgba(99, 102, 241, 0.4);
}

/* Global Background */
body, .gradio-container {
    background: radial-gradient(circle at 10% 20%, #1e1b4b, #0f172a 40%, #020617 100%) !important;
    color: var(--text-light) !important;
    font-family: 'Inter', sans-serif !important;
}

/* Typography Overrides */
h1, h2, h3, h4, h5 {
    font-family: 'Outfit', sans-serif !important;
    background: linear-gradient(135deg, #a5b4fc, #67e8f9);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    font-weight: 700 !important;
}

/* Glassmorphism Containers */
.glass-panel {
    background: var(--card-bg) !important;
    backdrop-filter: blur(16px) !important;
    -webkit-backdrop-filter: blur(16px) !important;
    border: 1px solid rgba(255,255,255,0.08) !important;
    border-radius: 24px !important;
    box-shadow: 0 8px 32px 0 rgba(0, 0, 0, 0.4) !important;
    padding: 24px;
    transition: transform 0.4s cubic-bezier(0.175, 0.885, 0.32, 1.275), box-shadow 0.4s ease;
}

.glass-panel:hover {
    box-shadow: var(--glow) !important;
}

/* Buttons */
button.primary {
    background: linear-gradient(135deg, var(--primary), var(--secondary)) !important;
    border: none !important;
    color: white !important;
    font-family: 'Outfit', sans-serif !important;
    font-weight: 600 !important;
    border-radius: 16px !important;
    padding: 14px 28px !important;
    transition: all 0.3s ease !important;
    box-shadow: 0 4px 20px rgba(99, 102, 241, 0.3) !important;
    text-transform: uppercase;
    letter-spacing: 1px;
}

button.primary:hover {
    transform: translateY(-3px) scale(1.02) !important;
    box-shadow: 0 8px 25px rgba(6, 182, 212, 0.5) !important;
    filter: brightness(1.15) !important;
}

/* Textareas */
textarea {
    background: rgba(15, 23, 42, 0.7) !important;
    border: 1px solid rgba(148, 163, 184, 0.2) !important;
    color: var(--text-light) !important;
    border-radius: 16px !important;
    font-size: 1.1rem !important;
    padding: 20px !important;
    transition: all 0.3s ease;
}

textarea:focus {
    border-color: var(--secondary) !important;
    box-shadow: 0 0 0 3px rgba(6, 182, 212, 0.3) !important;
    background: rgba(30, 41, 59, 0.8) !important;
    outline: none;
}

/* Response Box styling */
.response-box {
    background: linear-gradient(145deg, rgba(30, 41, 59, 0.7), rgba(15, 23, 42, 0.9)) !important;
    border-left: 4px solid var(--primary) !important;
    padding: 24px !important;
    border-radius: 0 20px 20px 0 !important;
    font-size: 1.15rem !important;
    line-height: 1.7 !important;
    animation: fadeIn 0.6s cubic-bezier(0.22, 1, 0.36, 1);
    box-shadow: inset 0 2px 10px rgba(0,0,0,0.2);
}

@keyframes fadeIn {
    from { opacity: 0; transform: translateY(20px); }
    to { opacity: 1; transform: translateY(0); }
}

/* Disclaimer */
.disclaimer { 
    background: rgba(234, 179, 8, 0.05); 
    border-left: 4px solid #eab308;
    padding: 16px 20px; 
    border-radius: 0 12px 12px 0; 
    font-size: 0.9em; 
    color: #fef08a;
    margin-bottom: 24px;
    letter-spacing: 0.5px;
}

/* Hide Gradio Footer */
footer { display: none !important; }
"""

# ─── Gradio Interface ───────────────────────────────────────────────────────

DISCLAIMER = """
⚠️ **MindSentinel is not a medical device and does not provide clinical diagnosis.**  
If you are in crisis, please contact a mental health professional or call a helpline immediately.
"""

WELCOME = """
# 🧠 MindSentinel 
## Your Proactive Mental Wellness Companion

Share how you're feeling today — a journal entry, a few thoughts, or just what's on your mind.  
I'll listen, reflect, and offer gentle support based on what you share.
"""

with gr.Blocks() as demo:
    
    with gr.Column(elem_classes=["glass-panel"]):
        gr.Markdown(WELCOME)
        gr.HTML(f'<div class="disclaimer">{DISCLAIMER}</div>')
        
    session_state = gr.State({})
    
    gr.HTML("<br>")
    
    with gr.Row():
        with gr.Column(scale=2):
            with gr.Column(elem_classes=["glass-panel"]):
                user_input = gr.Textbox(
                    label="How are you feeling today?",
                    placeholder="Type your thoughts here... (e.g. 'I had a really rough day at work, feeling exhausted and behind on everything...')",
                    lines=6,
                    max_lines=12,
                    show_label=False
                )
                submit_btn = gr.Button("Share with MindSentinel ✨", variant="primary", size="lg")
            
            gr.HTML("<br>")
            
            with gr.Column(elem_classes=["glass-panel"]):
                response_output = gr.Markdown(
                    label="MindSentinel's Response",
                    value="*Your personalized insights will appear here...*",
                    elem_classes=["response-box"]
                )
        
        with gr.Column(scale=1):
            with gr.Column(elem_classes=["glass-panel"]):
                gr.Markdown("### 📊 Wellness Insights")
                insights_output = gr.Markdown("*Share an entry to generate insights.*")
            
            gr.HTML("<br>")
                
            with gr.Column(elem_classes=["glass-panel"]):
                gr.Markdown("### 📈 30-Day Trajectory")
                trajectory_plot = gr.LinePlot(
                    x="x",
                    y="y",
                    title="Wellness Trend",
                    x_title="Sessions",
                    y_title="Wellness Score",
                    color="#06b6d4"
                )
            
            gr.HTML("<br>")
            
            with gr.Column(elem_classes=["glass-panel"]):
                gr.Markdown("""
                <div style='color: #fca5a5;'>
                <h3>🆘 Crisis Resources (India)</h3>
                <ul style='list-style-type: none; padding-left: 0; line-height: 1.8;'>
                    <li>📞 <b>iCall:</b> 9152987821</li>
                    <li>📞 <b>Vandrevala:</b> 1860-2662-345 <small>(24/7)</small></li>
                    <li>📞 <b>NIMHANS:</b> 080-46110007</li>
                    <li>🚨 <b>Emergency:</b> 112</li>
                </ul>
                </div>
                """)
    
    submit_btn.click(
        fn=run_mindsentinel,
        inputs=[user_input, session_state],
        outputs=[response_output, session_state, trajectory_plot, insights_output]
    )

if __name__ == "__main__":
    print("Launching MindSentinel World-Class UI...")
    demo.launch(
        server_name="0.0.0.0",
        server_port=7860,
        share=False,
        theme=gr.themes.Base(),
        css=CUSTOM_CSS
    )
