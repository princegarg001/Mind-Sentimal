from transformers import pipeline
import spacy
import re
from mindsentinel.state import MindSentinelState

# Load models once at startup
# Not forcing device=0 so it works on CPU as well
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
    "no motivation", "everything feels pointless", "just exist", "just existing"
]

SOCIAL_WITHDRAWAL_MARKERS = [
    "cancelled plans", "avoided", "didn't go", "stayed home", "ignored calls",
    "don't want to see", "avoiding people", "isolated", "alone again",
    "stopped going out", "stopped talking to people"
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
        "type_token_ratio": len(set(t.lower_ for t in words)) / max(len(words), 1) if words else 0.0
    }
    
    state.update({
        "emotions": emotions,
        "cognitive_distortions": list(set(detected_distortions)),
        "anhedonia_score": anhedonia_score,
        "social_withdrawal_score": social_withdrawal_score,
        "linguistic_features": linguistic_features
    })
    
    return state
