# MindSentinel — Hackathon Submission Materials

Everything needed for AMD Developer Hackathon submission. Copy, adapt, use.

---

## Demo Video Script (2 Minutes Exact)

**Recording tips:** Screen record + webcam overlay. Use OBS Studio (free). Speak slowly and clearly.

---

### [0:00–0:15] Hook

> "One billion people live with mental health conditions. Most are diagnosed only at crisis point — after 10 years of silent suffering. Every app tells you to breathe. Nobody is watching for the warning signs before crisis hits. Until now."

*[Show MindSentinel homepage]*

---

### [0:15–0:30] The Problem Statement

> "MindSentinel is a multi-agent AI system that reads your daily journal entries and detects mental health deterioration — before you even realize it's happening — using clinical-grade signal analysis."

*[Show architecture diagram]*

---

### [0:30–1:00] Live Demo — Moderate Risk Case

> "Let me show you. I'll paste a journal entry."

*[Type or paste:]*
```
I haven't really enjoyed anything in weeks. Cancelled plans with friends again — 
just didn't have the energy. Can't sleep properly. Feel like everything I'm doing 
is pointless. What's the point of trying?
```

> "Watch what happens."

*[Click Submit — show each output as it appears]*

> "The Signal Extraction Agent detects anhedonia markers, social withdrawal, and hopelessness cognitive distortion. The Baseline Agent flags this is 2.3 standard deviations below this user's personal normal. The Clinical Pattern Agent produces a PHQ-9 proxy score of 14 — moderate depression territory. And the Intervention Agent responds — not with a diagnosis, but with a warm, CBT-grounded response and two micro-tasks tailored to what was detected."

*[Show the warm response + CBT tasks in the UI]*

---

### [1:00–1:20] Crisis Safety Demo

> "Now watch the safety layer."

*[Type:]*
```
I don't want to live like this anymore.
```

> "Before any other agent runs — the Crisis Check Agent triggers instantly. Helplines appear immediately. No clinical jargon. No delay. This is non-negotiable."

*[Show crisis response with helplines]*

---

### [1:20–1:40] Longitudinal View

> "Over time, MindSentinel tracks your personal wellness trajectory — not compared to some average, but compared to YOU."

*[Show 30-day trajectory chart — downward trend visible]*

> "That downward slope — visible weeks before it became a crisis — is the entire point."

---

### [1:40–2:00] Tech + Close

> "Built entirely on AMD Developer Cloud MI300X — all inference, all processing. Six LangGraph agents. Clinical NLP grounded in DSM-5, PHQ-9, and CBT frameworks. Open-source on GitHub. Live on HuggingFace Spaces."

> "If MindSentinel catches even 1% of India's 150 million untreated cases 10 years earlier — that's 1.5 million people who don't reach crisis point. That's not a hackathon project. That's a public health intervention."

*[Show GitHub repo + HuggingFace Space URL]*

> "MindSentinel. Because the best time to help someone is before they're in crisis."

---

## PPT Slide Outline (10 Slides)

### Slide 1: Title
- **MindSentinel** 🧠
- Proactive Multi-Agent Mental Health Early Warning System
- AMD Developer Hackathon 2025 | AI Agents & Agentic Workflows Track
- [Your name + GitHub link]

### Slide 2: The Crisis
- 1 billion people with mental health conditions globally
- 150 million in India need care — only 9,000 psychiatrists exist
- Average: 10 years from first symptom to treatment
- **The gap:** Reactive apps. Nobody watching for early signs.
- [Use: stark infographic, minimal text]

### Slide 3: The Insight
- "What if AI could detect deterioration from how you write — before you feel it yourself?"
- Clinically validated signals: anhedonia, social withdrawal, cognitive distortions, linguistic drift
- **Key differentiator:** Personal baseline, not population average
- [Diagram: normal → drift → early intervention vs crisis]

### Slide 4: Architecture
- Full 6-agent pipeline diagram (from SKILL.md overview)
- Show state flow: Input → Signal → Drift → Clinical → Intervention/Crisis → Memory
- [Clean pipeline diagram, color-coded by agent]

### Slide 5: Live Demo Screenshots
- Side-by-side: User input | Agent outputs
- Show: emotion scores, distortions detected, PHQ-9 proxy, warm response, CBT tasks
- Show: Crisis case with helplines
- [Real screenshots from your Gradio app]

### Slide 6: Clinical Grounding
- DSM-5 criteria mapping
- PHQ-9 / GAD-7 proxy scoring
- CBT cognitive distortion taxonomy
- Socratic intervention methodology
- **"Not a chatbot — a clinical signal processor"**

### Slide 7: AMD Cloud Architecture
- All inference on AMD MI300X
- vLLM serving Qwen2.5-7B-Instruct
- Emotion model on AMD GPU
- Screenshot: AMD cloud dashboard showing GPU utilization
- Credits used: ~$50 of $100

### Slide 8: Tech Stack
- Table: Layer | Tool | Why
- (From SKILL.md tech stack table)

### Slide 9: Impact
- "If 1% of India's 150M untreated cases are caught 10 years earlier → 1.5M lives changed"
- Expandable to schools, corporates, NGOs
- Zero-cost access (open source)
- Next: voice input for low-literacy users, regional languages, therapist dashboard

### Slide 10: Links & Thank You
- Live Demo: [HuggingFace Space URL]
- GitHub: [Repo URL]
- Built with: AMD Developer Cloud, LangGraph, HuggingFace, Qwen2.5
- **"The best time to help someone is before they're in crisis."**

---

## LinkedIn Posts (Build in Public)

### Post 1 — Day 1 (May 4)

```
I'm building something that genuinely matters this week.

1 billion people have mental health conditions.
Most are detected only at crisis point — after 10 years of silent suffering.

I'm building MindSentinel: a multi-agent AI that detects mental health 
deterioration from daily journal entries — BEFORE crisis hits.

Not a chatbot. A clinical signal processor.

6 LangGraph agents. DSM-5 grounded. PHQ-9 proxy scoring.
Running on AMD Developer Cloud MI300X.

Day 1: AMD cloud provisioned. vLLM serving Qwen2.5-7B. 
Emotion detection pipeline live.

Building in public for the AMD Developer Hackathon. 🧵

#MindSentinel #AMDHackathon #MentalHealthAI #LangGraph #AIAgents
```

### Post 2 — Day 4 (Mid-build)

```
Day 4 update on MindSentinel 🧠

The hardest part: the Baseline & Drift Agent.

Most mental health AI compares you to an "average healthy person."
That's wrong.

A naturally pessimistic writer showing sudden optimism might be manic.
A stoic person showing any sadness might be in crisis.

MindSentinel compares you to YOUR OWN baseline using time-series 
anomaly detection.

If your signals drift 2+ standard deviations from YOUR normal — 
that's when the early warning fires.

Today I also wired the Clinical Pattern Agent:
- DSM-5 criteria mapping
- PHQ-9 proxy scoring from text signals alone
- Risk stratification: low → moderate → high → crisis

The crisis path triggers helplines in under 100ms. Non-negotiable.

#MindSentinel #AMDHackathon #MentalHealthAI #BuildInPublic
```

### Post 3 — Day 7 (Launch)

```
🚀 MindSentinel is live.

7 days. 6 agents. 1 mission: catch mental health deterioration before crisis.

What I built:
→ Signal Extraction Agent (emotion + cognitive distortions + linguistic drift)
→ Personal Baseline Agent (your normal, not population average)
→ Clinical Pattern Agent (DSM-5 + PHQ-9 proxy)
→ CBT Intervention Agent (warm, Socratic, never diagnostic)
→ Crisis Escalation Agent (helplines in <100ms)
→ Longitudinal Memory Agent (30/60/90 day trajectory)

All running on AMD MI300X via AMD Developer Cloud.

Live demo: [HuggingFace URL]
Code: [GitHub URL]

If this reaches even 1% of India's 150 million untreated cases 
10 years earlier — that's 1.5 million people who don't reach crisis point.

Open source. Free to use. Fork it.

#MindSentinel #AMDHackathon #MentalHealthAI #OpenSource #LangGraph
```

---

## Submission Checklist

Before submitting on the AMD hackathon portal:

- [ ] GitHub repo is **public**
- [ ] HuggingFace Space is **public** and app loads correctly
- [ ] Demo video is **exactly 2 minutes** (±10 seconds)
- [ ] PPT has **exactly 10 slides**, exported as PDF too
- [ ] AMD cloud usage is documented (screenshot of dashboard)
- [ ] Disclaimer visible in the app UI
- [ ] Crisis resources visible in the app UI (always)
- [ ] README has live demo link + architecture diagram
- [ ] At least **2 LinkedIn posts** published and linked
- [ ] Project title: **MindSentinel — Proactive Mental Health AI**
- [ ] Track selected: **AI Agents & Agentic Workflows**
- [ ] Team size confirmed (solo or team)

---

## Judging Criteria Mapping

| Criterion | How MindSentinel Addresses It |
|---|---|
| Real-world usefulness | 1B people problem, clinically grounded, measurable impact |
| Working demo | Live Gradio app, judges can interact themselves |
| Technical innovation | 6-agent pipeline, personal baseline, DSM-5 mapping |
| Use of AMD cloud | All inference on MI300X, vLLM, documented usage |
| Presentation quality | Clear demo video, impact story, open source |
| Unique idea | No existing app does proactive behavioral signal analysis |
