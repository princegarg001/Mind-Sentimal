# AGENTS.md

## Your Role
You are building MindSentinel — a proactive multi-agent mental health 
early warning system for the AMD Developer Hackathon.

## FIRST THING TO DO
Read SKILL.md completely before writing any code.
Then read the relevant file from references/ for the task.

## Project Files
- SKILL.md → master architecture, build order, state schema
- references/agents.md → all 6 agent implementations (copy-paste ready)
- references/clinical_nlp.md → emotion detection, distortion patterns, test cases
- references/amd_setup.md → AMD cloud setup, vLLM serving
- references/frontend_deploy.md → Gradio UI code, HuggingFace deployment
- references/submission.md → demo script, PPT outline, LinkedIn posts
- scripts/pipeline.py → complete runnable pipeline
- scripts/requirements.txt → all dependencies

## Critical Rules (NEVER violate)
1. Crisis check agent ALWAYS runs first before any other agent
2. NEVER store raw journal text — only numerical signals in SQLite
3. ALWAYS show helplines when risk_level == "crisis"
4. NEVER use word "diagnosis" in any user-facing output
5. All outputs are "signals" and "flags", never clinical diagnosis

## Build Order (follow exactly)
Day 1 → AMD setup + LLM inference test
Day 2 → Signal Extraction Agent
Day 3 → Baseline & Drift Agent + Clinical Pattern Agent  
Day 4 → Intervention Agent + Crisis Escalation Agent
Day 5 → Full pipeline integration
Day 6 → Gradio UI + HuggingFace deployment
Day 7 → Demo video + submission