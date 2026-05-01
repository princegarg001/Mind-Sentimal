# MindSentinel — Frontend & Deployment Reference

Complete guide to building the Gradio UI and deploying to HuggingFace Spaces + GitHub.

---

## UI Design Principles

- **Calming colors:** Soft blues, greens, warm whites — never harsh reds (except crisis alert)
- **Warm tone:** Never clinical. User sees a supportive companion, not a medical tool.
- **Progressive disclosure:** Don't show clinical scores by default. Put them in an expandable "Insights" section.
- **Crisis alert:** Bold, warm, immediate — not alarming in tone but impossible to miss.

---

## Complete Gradio App

```python
# app.py
import gradio as gr
import sqlite3
import json
import hashlib
from datetime import datetime
from pipeline import build_pipeline, MindSentinelState

# Initialize pipeline
pipeline = build_pipeline()

def generate_user_id(session_id: str) -> str:
    """Anonymized user ID from session."""
    return hashlib.sha256(session_id.encode()).hexdigest()[:16]

def format_cbt_tasks(tasks: list) -> str:
    if not tasks:
        return ""
    output = "\n\n💙 **Small steps for today:**\n"
    for task in tasks:
        output += f"\n**{task['task']}** ({task['duration']})\n{task['instruction']}\n"
    return output

def format_trajectory_chart(trajectory: list):
    """Returns data for Gradio line plot."""
    if not trajectory:
        return None
    x = list(range(len(trajectory)))
    return {"x": x, "y": trajectory}

def run_mindsentinel(user_input: str, session_state: dict) -> tuple:
    """Main pipeline runner called by Gradio."""
    
    if not user_input.strip():
        return "Please share something about how you're feeling today.", session_state, None, ""
    
    session_id = session_state.get("session_id", str(datetime.now().timestamp()))
    user_id = generate_user_id(session_id)
    
    # Build initial state
    state = MindSentinelState(
        user_id=user_id,
        session_id=session_id,
        raw_input=user_input,
        timestamp=datetime.now(),
        language="en",
        emotions={},
        cognitive_distortions=[],
        linguistic_features={},
        anhedonia_score=0.0,
        social_withdrawal_score=0.0,
        baseline_exists=False,
        drift_score=0.0,
        drift_direction="stable",
        anomaly_detected=False,
        phq9_proxy_score=0,
        gad7_proxy_score=0,
        risk_level="low",
        dsm5_flags=[],
        route_to_crisis=False,
        route_to_intervention=True,
        cbt_tasks=[],
        response_message="",
        crisis_triggered=False,
        helpline_shown=False,
        trusted_contact_alerted=False,
        trajectory_30d=[],
        weekly_summary="",
        exam_readiness=0.0
    )
    
    # Run pipeline
    config = {"configurable": {"thread_id": session_id}}
    final_state = pipeline.invoke(state, config)
    
    # Build response
    response = final_state["response_message"]
    response += format_cbt_tasks(final_state["cbt_tasks"])
    
    # Trajectory data for chart
    traj = final_state.get("trajectory_30d", [])
    chart_data = {"x": list(range(len(traj))), "y": traj} if traj else None
    
    # Insights panel (collapsed by default)
    risk = final_state["risk_level"]
    risk_emoji = {"low": "🟢", "moderate": "🟡", "high": "🟠", "crisis": "🔴"}.get(risk, "⚪")
    
    insights = f"""
**Wellness Signals** {risk_emoji}
- Mood drift: {final_state['drift_direction'].title()} ({final_state['drift_score']:+.2f} σ)
- Risk level: {risk.title()}
- Weekly trend: {final_state.get('weekly_summary', 'Building your baseline...')}

*These are behavioral signals, not clinical diagnoses.*
    """.strip()
    
    # Update session state
    session_state["session_id"] = session_id
    
    return response, session_state, chart_data, insights


# ─── Gradio Interface ───────────────────────────────────────────────────────

DISCLAIMER = """
⚠️ **MindSentinel is not a medical device and does not provide clinical diagnosis.**  
If you are in crisis, please contact a mental health professional or call a helpline immediately.
"""

WELCOME = """
# 🧠 MindSentinel

*Your proactive mental wellness companion*

Share how you're feeling today — a journal entry, a few thoughts, or just what's on your mind.  
I'll listen, reflect, and offer gentle support based on what you share.
"""

with gr.Blocks(
    theme=gr.themes.Soft(
        primary_hue="blue",
        secondary_hue="cyan",
        neutral_hue="slate"
    ),
    css="""
        .disclaimer { background: #fff3cd; padding: 12px; border-radius: 8px; font-size: 0.85em; }
        .response-box { background: #f0f7ff; border-radius: 12px; padding: 16px; }
        .crisis-alert { background: #fff0f0; border: 2px solid #ff6b6b; border-radius: 12px; padding: 16px; }
    """
) as demo:
    
    gr.Markdown(WELCOME)
    gr.HTML(f'<div class="disclaimer">{DISCLAIMER}</div>')
    
    session_state = gr.State({})
    
    with gr.Row():
        with gr.Column(scale=2):
            user_input = gr.Textbox(
                label="How are you feeling today?",
                placeholder="Share your thoughts, feelings, or what's been on your mind... (This is private and not stored as text)",
                lines=5,
                max_lines=10
            )
            submit_btn = gr.Button("Share with MindSentinel 💙", variant="primary", size="lg")
            
            response_output = gr.Markdown(
                label="MindSentinel's Response",
                elem_classes=["response-box"]
            )
        
        with gr.Column(scale=1):
            with gr.Accordion("📊 Wellness Insights", open=False):
                insights_output = gr.Markdown()
            
            with gr.Accordion("📈 30-Day Wellness Trajectory", open=False):
                trajectory_plot = gr.LinePlot(
                    x="x",
                    y="y",
                    title="Your Wellness Score Over Time",
                    x_title="Days Ago",
                    y_title="Wellness Score",
                    color="#4299e1"
                )
            
            gr.Markdown("""
            ---
            **🆘 Crisis Resources (India)**
            - iCall: **9152987821**
            - Vandrevala: **1860-2662-345** (24/7)
            - NIMHANS: **080-46110007**
            - Emergency: **112**
            """)
    
    submit_btn.click(
        fn=run_mindsentinel,
        inputs=[user_input, session_state],
        outputs=[response_output, session_state, trajectory_plot, insights_output]
    )
    
    user_input.submit(
        fn=run_mindsentinel,
        inputs=[user_input, session_state],
        outputs=[response_output, session_state, trajectory_plot, insights_output]
    )

if __name__ == "__main__":
    demo.launch(
        server_name="0.0.0.0",
        server_port=7860,
        share=True  # Creates public *.gradio.live URL for demo
    )
```

---

## HuggingFace Spaces Deployment

### 1. Create the Space

1. Go to https://huggingface.co/spaces
2. Click **Create new Space**
3. Settings:
   - **Space name:** `mindsentinel`
   - **SDK:** Gradio
   - **Hardware:** CPU Basic (free) or GPU if available
   - **Visibility:** Public

### 2. Required Files

```
mindsentinel-space/
├── app.py              ← Your Gradio app
├── pipeline.py         ← LangGraph pipeline
├── config.py           ← AMD endpoint config
├── requirements.txt    ← Dependencies
└── README.md           ← Space card (important for judges!)
```

### 3. Space README (Hackathon Card)

```markdown
---
title: MindSentinel
emoji: 🧠
colorFrom: blue
colorTo: cyan
sdk: gradio
sdk_version: 4.0.0
app_file: app.py
pinned: true
license: mit
---

# MindSentinel 🧠

**Proactive Multi-Agent Mental Health Early Warning System**

Built for the AMD Developer Hackathon 2025 | Track: AI Agents & Agentic Workflows

## What It Does
MindSentinel detects mental health deterioration from daily journal entries — 
BEFORE crisis hits — using a 6-agent LangGraph pipeline with clinical NLP.

## Tech Stack
- AMD Developer Cloud (MI300X) — LLM inference
- Qwen2.5-7B-Instruct — Core language model  
- LangGraph — Multi-agent orchestration
- j-hartmann/emotion-english-distilroberta — Emotion detection
- Gradio — Frontend

## ⚠️ Disclaimer
Not a medical device. Not a clinical diagnosis tool. 
If in crisis: iCall 9152987821 | Vandrevala 1860-2662-345 (24/7)
```

### 4. Push to Spaces

```bash
git clone https://huggingface.co/spaces/YOUR_USERNAME/mindsentinel
cd mindsentinel
# Copy your files
cp app.py pipeline.py config.py requirements.txt README.md .
git add .
git commit -m "Initial MindSentinel deployment"
git push
```

---

## GitHub Repository Setup

```
mindsentinel/
├── README.md           ← Comprehensive project README
├── app.py              ← Gradio frontend
├── pipeline.py         ← LangGraph pipeline
├── agents/
│   ├── signal_extraction.py
│   ├── baseline_drift.py
│   ├── clinical_pattern.py
│   ├── intervention.py
│   ├── crisis_escalation.py
│   └── longitudinal_memory.py
├── config.py
├── requirements.txt
├── setup/
│   └── amd_setup.sh    ← AMD cloud setup script
└── demo/
    └── demo_video_script.md
```

### GitHub README Template

```markdown
# 🧠 MindSentinel

> Proactive multi-agent AI system for early mental health deterioration detection

[![HuggingFace Space](https://img.shields.io/badge/🤗-Live%20Demo-yellow)](https://huggingface.co/spaces/YOUR_USERNAME/mindsentinel)
[![AMD Developer Cloud](https://img.shields.io/badge/AMD-Developer%20Cloud-ED1C24)](https://cloud.amd.com)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

## The Problem
1 billion people live with mental health conditions. Average time from first symptom to treatment: **10 years**.
Every existing app is reactive. MindSentinel is **proactive**.

## How It Works
[Architecture diagram / GIF of demo here]

## Agent Pipeline
1. 🚨 Crisis Check Agent
2. 📡 Signal Extraction Agent  
3. 📊 Baseline & Drift Agent
4. 🏥 Clinical Pattern Agent
5. 💙 Intervention Agent
6. 📈 Longitudinal Memory Agent

## Quick Start
\`\`\`bash
git clone https://github.com/YOUR_USERNAME/mindsentinel
cd mindsentinel
pip install -r requirements.txt
python app.py
\`\`\`

## Built With AMD
All LLM inference runs on AMD MI300X via AMD Developer Cloud.
[Screenshot of AMD cloud dashboard here]

## ⚠️ Disclaimer
Not a clinical diagnosis tool. Crisis resources always shown when risk detected.
```
