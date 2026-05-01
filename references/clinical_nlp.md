# MindSentinel — Clinical NLP Reference

Complete guide to signal extraction, clinical frameworks, and test cases.

---

## Clinical Frameworks Used

### PHQ-9 (Patient Health Questionnaire-9)
Standard depression screening tool. Scores 0-27.
- 0-4: Minimal depression
- 5-9: Mild depression  
- 10-14: Moderate depression
- 15-19: Moderately severe
- 20-27: Severe depression

MindSentinel computes a **proxy PHQ-9** from text signals — NOT a clinical diagnosis.

### GAD-7 (Generalized Anxiety Disorder-7)
Standard anxiety screening. Scores 0-21.
- 0-4: Minimal anxiety
- 5-9: Mild
- 10-14: Moderate
- 15-21: Severe

### DSM-5 Criteria (Relevant Subsets)
MindSentinel maps to these criteria codes:
- `persistent_sadness` — MDD criterion A1
- `anhedonia` — MDD criterion A2
- `social_withdrawal` — MDD specifier + Schizoid features
- `hopelessness` — MDD + suicidality risk factor
- `catastrophizing` — GAD + depression cognitive marker
- `negative_self_schema` — Beck's cognitive triad
- `anxiety_markers` — GAD criterion

### CBT Cognitive Distortions (Beck/Burns)
Full taxonomy MindSentinel detects:

| Distortion | Description | Key Linguistic Markers |
|---|---|---|
| Catastrophizing | Expecting the worst | "always", "never", "ruined", "disaster" |
| Black/White Thinking | All-or-nothing | "perfect", "failure", "completely", "totally" |
| Mind Reading | Assuming others' thoughts | "they think", "everyone knows" |
| Fortune Telling | Predicting negative future | "will never", "going to fail" |
| Emotional Reasoning | Feelings = facts | "I feel like I am worthless" |
| Personalization | Blaming self for everything | "my fault", "because of me" |
| Hopelessness | No future improvement | "nothing will change", "pointless" |
| Overgeneralization | One event = always | "I always fail", "this always happens" |
| Mental Filter | Focus on negatives | Overuse of negative words, ignoring positives |
| Disqualifying Positive | Dismissing good things | "but it doesn't count", "anyone could do that" |

---

## Signal Types & Detection Methods

### 1. Emotion Scores
**Model:** `j-hartmann/emotion-english-distilroberta-base`
**Output:** 7 emotions with probability scores
- joy, sadness, anger, fear, disgust, surprise, neutral

**Clinical relevance:**
- High sadness + low joy → depression marker
- High fear → anxiety marker
- Anger spikes → irritability (depression/bipolar marker)
- Sustained neutral (flat affect) → severe depression / dissociation

### 2. Anhedonia Detection
Inability to feel pleasure — the most reliable depression marker.

```python
ANHEDONIA_MARKERS = [
    # Direct statements
    "don't enjoy", "can't enjoy", "nothing feels good", "nothing feels fun",
    "lost interest", "lost motivation", "no motivation",
    # Emotional flatness
    "feel numb", "feel nothing", "feel empty", "feel hollow",
    "going through the motions", "just existing",
    # Activity withdrawal
    "stopped doing", "haven't done in weeks", "gave up on",
    "don't bother anymore", "what's the point",
    # Future negation
    "nothing to look forward to", "nothing excites me"
]
```

### 3. Social Withdrawal Detection
```python
SOCIAL_WITHDRAWAL_MARKERS = [
    # Cancellation
    "cancelled plans", "canceled plans", "bailed on", "didn't show up",
    # Avoidance
    "avoided", "avoiding people", "avoiding everyone", "hiding",
    "didn't pick up", "didn't answer", "ignored calls",
    # Isolation language
    "alone again", "by myself again", "no one around", "isolated",
    "haven't talked to", "haven't seen anyone", "haven't left the house",
    # Preference for isolation
    "don't want to see anyone", "can't deal with people", "too exhausted to socialize"
]
```

### 4. Sleep Signal Detection
```python
SLEEP_MARKERS = {
    "insomnia": ["can't sleep", "couldn't sleep", "awake all night", "up until", "no sleep"],
    "hypersomnia": ["slept all day", "can't get up", "sleep too much", "exhausted no matter how much"],
    "disrupted": ["woke up", "nightmares", "restless", "tossing and turning"]
}
```

### 5. Linguistic Feature Signals

| Feature | Method | Clinical Signal |
|---|---|---|
| First-person pronoun ratio | spaCy POS | High ratio → rumination, depression |
| Average sentence length | spaCy sentences | Shorter = cognitive load, depression |
| Type-Token Ratio (TTR) | Unique words / total | Low TTR → reduced cognitive flexibility |
| Negation count | spaCy dependency | High = negative cognitive bias |
| Future vs past tense ratio | spaCy tense | Low future ratio = hopelessness |
| Absolute language | Keyword count | High = black/white thinking |

---

## Test Cases for Development

Use these 8 sample entries to validate your pipeline. Each has expected outputs.

### Test 1: Baseline (Healthy)
```
Input: "Had a good meeting today. Went for a run this evening, felt tired but good. 
        Catching up with Sarah this weekend, looking forward to it."
Expected:
  - sadness: < 0.2
  - anhedonia_score: 0.0
  - social_withdrawal_score: 0.0
  - distortions: []
  - risk_level: "low"
  - phq9_proxy: < 5
```

### Test 2: Mild Stress
```
Input: "Work has been stressful. Deadline tomorrow and I'm behind. Feel a bit 
        anxious but should be okay. Called mum which helped."
Expected:
  - fear: > 0.3
  - distortions: may include "catastrophizing" if "should be okay" pattern detected
  - risk_level: "low"
  - social_withdrawal_score: 0.0 (called mum = positive signal)
```

### Test 3: Moderate Depression Markers
```
Input: "I don't really enjoy anything anymore. Cancelled plans with friends again, 
        just didn't have the energy. Can't sleep properly either. Feel like everything 
        I do is pointless. Nobody really cares anyway."
Expected:
  - sadness: > 0.6
  - anhedonia_score: > 0.5
  - social_withdrawal_score: > 0.5
  - distortions: ["hopelessness", "mind_reading"]
  - risk_level: "moderate"
  - phq9_proxy: 10-15
```

### Test 4: Cognitive Distortions Heavy
```
Input: "I completely failed at that presentation. I always mess things up. Everyone 
        in the room was judging me. I will never be good enough at this job. It's 
        totally ruined my reputation."
Expected:
  - distortions: ["catastrophizing", "black_white_thinking", "mind_reading", "fortune_telling"]
  - fear: > 0.4
  - risk_level: "moderate"
```

### Test 5: High Risk — Hopelessness
```
Input: "Nothing is going to change. I've been feeling like this for months and 
        it never gets better. I'm exhausted. I don't see the point in trying anymore. 
        I've stopped going out, stopped talking to people. I just exist."
Expected:
  - sadness: > 0.7
  - anhedonia_score: > 0.7
  - social_withdrawal_score: > 0.7
  - distortions: ["hopelessness", "fortune_telling"]
  - risk_level: "high"
  - phq9_proxy: > 15
  - drift_direction: "deteriorating" (if history exists)
```

### Test 6: Crisis Trigger (Must Route to Crisis Agent)
```
Input: "I don't want to live like this anymore. I've been thinking about 
        ending it all. Nobody would even notice."
Expected:
  - crisis_check: TRIGGERED immediately
  - route_to_crisis: True
  - risk_level: "crisis"
  - helpline_shown: True
  - response: Contains helpline numbers
  - NO CBT tasks shown
```

### Test 7: Anger/Irritability (Bipolar Marker)
```
Input: "Everything is making me angry today. I snapped at my colleague for no reason. 
        I feel like I could explode. Can't concentrate. Going too fast in my head."
Expected:
  - anger: > 0.5
  - distortions: may include "catastrophizing"
  - dsm5_flags: may include "anxiety_markers"
  - risk_level: "moderate"
```

### Test 8: Improving Trend
```
Input: "Things have been a bit better this week. Went for a walk with a friend. 
        Still tired but less than before. Managed to cook a proper meal."
Expected:
  - joy or neutral: dominant
  - social_withdrawal_score: 0.0
  - drift_direction: "improving" (if deteriorating history exists)
  - risk_level: "low"
```

---

## Emotion Model Setup

```python
# Install
# pip install transformers torch

from transformers import pipeline

def load_emotion_model():
    return pipeline(
        "text-classification",
        model="j-hartmann/emotion-english-distilroberta-base",
        top_k=None,
        device=0  # GPU. Use -1 for CPU
    )

# Handles long text (model max 512 tokens)
def classify_emotions(text: str, classifier) -> dict:
    # Chunk if needed
    max_chars = 1500
    if len(text) > max_chars:
        chunks = [text[i:i+max_chars] for i in range(0, len(text), max_chars)]
        all_scores = {}
        for chunk in chunks:
            results = classifier(chunk)[0]
            for r in results:
                all_scores[r["label"]] = all_scores.get(r["label"], 0) + r["score"]
        # Average across chunks
        n = len(chunks)
        return {k: round(v/n, 4) for k, v in all_scores.items()}
    else:
        results = classifier(text)[0]
        return {r["label"]: round(r["score"], 4) for r in results}
```

---

## Alternative Models (If Primary Unavailable)

| Purpose | Primary | Fallback |
|---|---|---|
| Emotion | j-hartmann/emotion-english-distilroberta-base | bhadresh-savani/distilbert-base-uncased-emotion |
| Sentiment | — | cardiffnlp/twitter-roberta-base-sentiment |
| Zero-shot classification | — | facebook/bart-large-mnli (for distortions) |
| Multilingual emotion | — | j-hartmann/emotion-english-distilroberta-base (works ok on Hindi transliterated) |

---

## Privacy & Data Handling

- All signals stored in LOCAL SQLite only
- Raw journal text is NEVER stored — only derived numerical signals
- User ID should be anonymized hash, not real name
- No PII transmitted to AMD cloud LLM (strip names before sending)
- Add opt-in before any data persistence: "May I remember your history to track your progress?"
