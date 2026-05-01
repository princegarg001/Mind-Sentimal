---
name: mindsentinel
description: >
  Build MindSentinel — a proactive multi-agent mental health early warning and support system
  using LangGraph, AMD Developer Cloud, and clinical NLP. Use this skill whenever the user wants
  to build, extend, debug, or deploy any part of the MindSentinel system. Triggers include:
  setting up the agent pipeline, writing signal extraction code, building the baseline/drift agent,
  implementing DSM-5 clinical mapping, building CBT intervention logic, adding crisis escalation,
  deploying to Hugging Face Spaces, generating demo scripts, or preparing hackathon submission
  materials. Also triggers for: "mental health AI", "emotion detection agent", "cognitive distortion
  detection", "PHQ-9 scoring", "LangGraph mental health", "AMD cloud AI app", or any request to
  work on an agentic mental health system.
---

# MindSentinel — Complete Build Skill

A proactive, clinically-grounded multi-agent AI system that detects mental health deterioration
from daily text input BEFORE crisis hits — and deploys personalized CBT-based interventions.

---

## Quick Reference

| Component | File | Purpose |
|---|---|---|
| Agent pipeline | `references/agents.md` | All 6 LangGraph agents, state schema, routing |
| Clinical NLP | `references/clinical_nlp.md` | Signal extraction, DSM-5 mapping, PHQ-9 proxy |
| AMD cloud setup | `references/amd_setup.md` | Cloud config, model serving, credits usage |
| Frontend & deploy | `references/frontend_deploy.md` | Gradio UI, HuggingFace Spaces, GitHub setup |
| Hackathon materials | `references/submission.md` | Demo script, PPT outline, LinkedIn posts |
| Full pipeline script | `scripts/pipeline.py` | End-to-end runnable pipeline |
| Gradio app | `scripts/app.py` | Complete deployable frontend |
| Requirements | `scripts/requirements.txt` | All dependencies |

**Always read the relevant reference file before writing code for that component.**

---

## System Architecture Overview

```
User Input (journal / voice note / daily check-in)
                    ↓
        [SIGNAL EXTRACTION AGENT]
        Linguistic features, emotion intensity,
        cognitive distortion markers
                    ↓
        [BASELINE & DRIFT AGENT]
        Personal baseline builder,
        time-series anomaly detection
                    ↓
        [CLINICAL PATTERN AGENT]
        DSM-5 proxy mapping, PHQ-9/GAD-7 scoring,
        risk stratification
                    ↓
           ┌────────┴────────┐
           ↓                 ↓
  [INTERVENTION AGENT]  [CRISIS ESCALATION AGENT]
  CBT micro-tasks,      Acute risk detection,
  breathing exercises,  helpline routing,
  journaling prompts    trusted contact alert
           ↓
  [LONGITUDINAL MEMORY AGENT]
  30/60/90 day trajectory,
  weekly insight reports,
  knowledge graph per user
```

---

## Tech Stack

| Layer | Tool | Notes |
|---|---|---|
| LLM | `Qwen/Qwen2.5-7B-Instruct` | Best multilingual open-source |
| Agent Framework | LangGraph 0.2+ | Stateful multi-agent with persistence |
| Emotion Detection | `j-hartmann/emotion-english-distilroberta-base` | Clinical-grade HuggingFace model |
| Clinical NLP | Custom classifiers + rule engine | See `references/clinical_nlp.md` |
| Time-series | Prophet + pandas | Drift detection from personal baseline |
| Memory | LangGraph SQLite checkpointer | 90-day user trajectory |
| Compute | AMD Developer Cloud (MI300X) | All inference, use $100 credits |
| Frontend | Gradio 4.x | Calming UI, multilingual |
| Deployment | HuggingFace Spaces + GitHub | Hackathon submission |

---

## Build Order (7-Day Plan)

Follow this sequence exactly. Each day builds on the last.

### Day 1 — Foundation
1. Read `references/amd_setup.md` → provision AMD cloud instance
2. Install dependencies from `scripts/requirements.txt`
3. Test LLM inference (Qwen2.5) end-to-end
4. Test emotion model pipeline
5. Verify GPU utilization on AMD hardware

### Day 2 — Signal Extraction Agent
1. Read `references/clinical_nlp.md` → understand all signal types
2. Implement `SignalExtractionAgent` (see `references/agents.md`)
3. Test with 5 sample journal entries (provided in `references/clinical_nlp.md`)
4. Validate: emotion scores, distortion flags, linguistic features all populate

### Day 3 — Baseline & Clinical Agents
1. Implement `BaselineDriftAgent` with SQLite time-series storage
2. Implement `ClinicalPatternAgent` with PHQ-9 proxy scoring
3. Wire both into LangGraph state machine
4. Test: feed 7 days of entries, verify drift detection fires

### Day 4 — Intervention & Crisis Agents
1. Implement `InterventionAgent` with CBT task library
2. Implement `CrisisEscalationAgent` with safety classifier
3. Add crisis keyword detection layer (NON-NEGOTIABLE safety feature)
4. Test crisis path end-to-end with test inputs

### Day 5 — Longitudinal Memory Agent + Full Pipeline
1. Implement `LongitudinalMemoryAgent` with knowledge graph
2. Wire all 6 agents into complete LangGraph pipeline
3. Run `scripts/pipeline.py` end-to-end
4. Fix integration bugs

### Day 6 — Frontend + Deployment
1. Read `references/frontend_deploy.md`
2. Build Gradio app from `scripts/app.py`
3. Deploy to HuggingFace Spaces
4. Push to GitHub (public repo)
5. Smoke test live deployment

### Day 7 — Submission
1. Read `references/submission.md`
2. Record demo video (follow exact script)
3. Build PPT from provided outline
4. Write LinkedIn posts (provided)
5. Submit on AMD hackathon portal

---

## LangGraph State Schema

All agents share this state object. Never modify without updating all agents.

```python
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
```

---

## Critical Safety Rules

These are NON-NEGOTIABLE. Implement before any demo.

1. **Never diagnose.** All outputs are "signals" and "flags", never "diagnosis"
2. **Crisis keyword list** must be checked FIRST, before any agent runs
3. **Crisis keywords** (minimum): `["suicide", "kill myself", "end it all", "don't want to live", "harm myself", "self-harm"]`
4. **Always show helpline** when `risk_level == "crisis"` — no exceptions
5. **India helplines to include:**
   - iCall: 9152987821
   - Vandrevala Foundation: 1860-2662-345 (24/7)
   - NIMHANS: 080-46110007
6. **Disclaimer** must appear in UI: *"MindSentinel is not a medical device and does not provide clinical diagnosis. If you are in crisis, please contact a mental health professional immediately."*
7. **Data privacy**: All user data stored locally. No data sent to external APIs except AMD-hosted LLM.

---

## Key Design Principles

### Proactive, Not Reactive
Don't wait for user to say "I feel bad." Detect deterioration from WHAT they write, HOW they write it, and how it compares to THEIR OWN baseline.

### Personal Baseline (Not Population)
Every user has a unique emotional baseline. A naturally pessimistic writer showing sudden optimism may be manic — don't compare to "average happy person." Compare to THEIR average.

### Socratic Response Style
Don't give answers or tell users what they're feeling. Ask gentle questions. The `InterventionAgent` should never say "You seem depressed." It says "I noticed you mentioned feeling disconnected — can you tell me more about that?"

### Clinical Grounding
Every output maps to real clinical frameworks: DSM-5, PHQ-9, GAD-7, Bloom's cognitive model, CBT. This is what separates MindSentinel from a chatbot.

---

## When You're Asked To...

| Task | Go To |
|---|---|
| Set up AMD cloud / install deps | `references/amd_setup.md` |
| Build or debug any agent | `references/agents.md` |
| Improve emotion / distortion detection | `references/clinical_nlp.md` |
| Build or fix the Gradio UI | `references/frontend_deploy.md` |
| Deploy to HuggingFace / GitHub | `references/frontend_deploy.md` |
| Write demo script / PPT / LinkedIn | `references/submission.md` |
| Run the full pipeline | `scripts/pipeline.py` |
| Launch the app | `scripts/app.py` |
