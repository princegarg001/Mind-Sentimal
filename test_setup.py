import warnings
warnings.filterwarnings("ignore")

from transformers import pipeline

def test_emotion_model():
    print("Loading emotion model...")
    # Not using device=0 for better compatibility on arbitrary systems unless GPU is requested
    clf = pipeline(
        "text-classification",
        model="j-hartmann/emotion-english-distilroberta-base",
        top_k=None,
    )
    result = clf("I feel really sad and hopeless today.")
    print(f"Emotion OK: {result}")

if __name__ == "__main__":
    test_emotion_model()
    print("\n[SUCCESS] Emotion model test passed!")
