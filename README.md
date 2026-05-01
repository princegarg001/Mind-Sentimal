---
title: MindSentinel
emoji: 🧠
colorFrom: indigo
colorTo: cyan
sdk: gradio
sdk_version: 4.0.0
app_file: app.py
pinned: true
license: mit
---

# 🧠 MindSentinel

> **Proactive Multi-Agent AI System for Early Mental Health Deterioration Detection**

[![HuggingFace Space](https://img.shields.io/badge/🤗-Live%20Demo-yellow)](https://huggingface.co/spaces/princegarg001/mindsentinel)
[![AMD Developer Cloud](https://img.shields.io/badge/AMD-Developer%20Cloud-ED1C24)](https://cloud.amd.com)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

*Built for the AMD Developer Hackathon 2025 | Track: AI Agents & Agentic Workflows*

---

## 🛑 The Problem
Over **1 billion people** live with mental health conditions globally. The average time from the first symptom to receiving clinical treatment is **10 years**. Current mental health applications are entirely *reactive*—users must realize they are in distress and actively seek out a "chat bot" for help. 

## 🌟 The Solution: Proactive Detection
**MindSentinel** is a proactive early-warning system. By analyzing a user's daily journal entries in the background, a swarm of specialized AI agents measures subtle linguistic shifts, tracks anhedonia, detects cognitive distortions, and maps a personalized wellness baseline. 

It detects the onset of deterioration **before** a crisis hits, intervening with clinically-grounded CBT micro-tasks and escalating to crisis protocols if severe risk is detected.

---

## 🏗️ System Architecture

MindSentinel utilizes a strictly orchestrated **LangGraph State Machine** consisting of 7 distinct agents operating sequentially and conditionally.

```mermaid
graph TD
    User([User Journal Entry]) --> Gate{Crisis Gate}
    
    Gate -->|No Immediate Crisis| SE[Signal Extraction Agent]
    Gate -->|Emergency Keywords| Crisis[Crisis Escalation Agent]
    
    SE -->|Linguistic & Emotion Data| BD[Baseline & Drift Agent]
    BD -->|Time-Series Z-Scores| CP[Clinical Pattern Agent]
    
    CP -->|PHQ-9 / Risk Stratification| Eval{Risk Level?}
    
    Eval -->|Low / Moderate / High| Intervene[Intervention Agent]
    Eval -->|Crisis Triggered| Crisis
    
    Intervene -->|Socratic Prompts & CBT Tasks| LM[Longitudinal Memory Agent]
    Crisis -->|Helplines & Safety Prompts| LM
    
    LM --> DB[(SQLite Trajectory DB)]
    LM --> Out([Gradio World-Class UI])
```

### The 7-Agent Pipeline

1. **🚨 Crisis Check Node:** The safety gate. Scans raw input for immediate self-harm or crisis terminology before any heavy processing occurs.
2. **📡 Signal Extraction Agent:** Uses local HuggingFace models (`j-hartmann/emotion-english-distilroberta`) and Regex to extract 7 dimensions of emotion, 8 types of CBT cognitive distortions, anhedonia markers, and social withdrawal signals.
3. **📊 Baseline & Drift Agent:** Computes a personalized 30-day moving average and standard deviation (baseline). Triggers an "anomaly" if the current signal drifts > 1.5σ from the user's norm.
4. **🏥 Clinical Pattern Agent:** Synthesizes signals into clinical proxies (PHQ-9 and GAD-7) and checks against DSM-5 criteria flags to stratify risk.
5. **💙 Intervention Agent:** If safe, generates a warm, empathetic response using Socratic questioning and assigns 1-2 micro-CBT tasks (e.g., Box Breathing, Behavioral Activation) tailored to the exact cognitive distortion detected.
6. **🆘 Crisis Escalation Agent:** If crisis is detected, bypasses intervention and immediately surfaces localized and international emergency helplines.
7. **📈 Longitudinal Memory Agent:** Analyzes the 30-day trajectory to generate a weekly wellness summary and trend report.

---

## ⚡ Tech Stack & Hardware

- **Compute:** Built to run LLM inference on the **AMD Developer Cloud (MI300X)** using `vLLM`.
- **Core LLM:** `Qwen/Qwen2.5-7B-Instruct`
- **NLP Models:** HuggingFace `transformers` and `spaCy`
- **Orchestration:** LangGraph & LangChain
- **Database:** SQLite (Checkpointer & Time-Series data)
- **Frontend:** Gradio (with fully customized Glassmorphism CSS & UI)

---

## 🚀 Quick Start (Local Setup)

```bash
# 1. Clone the repository
git clone https://github.com/princegarg001/Mind-Sentimal.git
cd Mind-Sentimal

# 2. Create and activate a virtual environment
python -m venv venv
source venv/bin/activate  # On Windows use: .\venv\Scripts\activate

# 3. Install dependencies
pip install -r scripts/requirements.txt

# 4. Run the World-Class Gradio UI
python app.py
```
*The app will launch locally at `http://127.0.0.1:7860` with a premium dark-mode glassmorphism UI.*

---

## ⚠️ Disclaimer
**MindSentinel is NOT a medical device and does not provide clinical diagnoses.** It is an experimental behavioral tracking system. If you are in crisis, please contact emergency services or a mental health professional immediately.
