# MindSentinel — AMD Developer Cloud Setup

Step-by-step guide to provision AMD cloud, serve the LLM, and use your $100 credits.

---

## Step 1: Get Access

1. Go to https://www.amd.com/en/developer/resources/ml-developers.html
2. Sign up for **AMD AI Developer Program**
3. You'll receive:
   - $100 cloud credits (emailed within 24h)
   - Access to AMD Developer Cloud portal
   - Access to MI300X GPU instances

---

## Step 2: Provision an Instance

1. Log into AMD Developer Cloud: https://cloud.amd.com
2. Create a new instance:
   - **Instance type:** MI300X (recommended for LLM inference)
   - **OS:** Ubuntu 22.04
   - **Storage:** 100GB minimum (models are large)
3. Note your instance IP address

---

## Step 3: SSH & Environment Setup

```bash
# SSH into your instance
ssh -i your-key.pem ubuntu@<YOUR-AMD-INSTANCE-IP>

# Update system
sudo apt update && sudo apt upgrade -y

# Install Python 3.11
sudo apt install python3.11 python3.11-pip python3.11-venv -y

# Create virtual environment
python3.11 -m venv mindsentinel-env
source mindsentinel-env/bin/activate

# Install ROCm (AMD GPU support) - usually pre-installed on AMD cloud
# Verify:
rocm-smi
```

---

## Step 4: Install Dependencies

```bash
# Install PyTorch for ROCm (AMD GPU)
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/rocm5.7

# Install all MindSentinel dependencies
pip install -r requirements.txt
```

---

## Step 5: Download & Serve the LLM

We use **Qwen2.5-7B-Instruct** — best open-source multilingual model for this use case.

```bash
# Install vLLM (fastest inference server, supports ROCm)
pip install vllm

# Download model from HuggingFace
huggingface-cli download Qwen/Qwen2.5-7B-Instruct --local-dir ./models/qwen2.5-7b

# Serve with vLLM (AMD GPU)
python -m vllm.entrypoints.openai.api_server \
  --model ./models/qwen2.5-7b \
  --host 0.0.0.0 \
  --port 8000 \
  --dtype float16 \
  --max-model-len 4096 \
  --gpu-memory-utilization 0.9

# Test the server
curl http://localhost:8000/v1/models
```

---

## Step 6: Configure MindSentinel to Use AMD LLM

```python
# config.py
AMD_LLM_BASE_URL = "http://localhost:8000/v1"
AMD_LLM_MODEL = "Qwen/Qwen2.5-7B-Instruct"

# Using OpenAI-compatible client (vLLM exposes OpenAI API)
from openai import OpenAI

amd_client = OpenAI(
    base_url=AMD_LLM_BASE_URL,
    api_key="not-needed"  # vLLM doesn't require auth locally
)

def call_amd_llm(prompt: str, system: str = "", max_tokens: int = 512) -> str:
    messages = []
    if system:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": prompt})
    
    response = amd_client.chat.completions.create(
        model=AMD_LLM_MODEL,
        messages=messages,
        max_tokens=max_tokens,
        temperature=0.7
    )
    return response.choices[0].message.content
```

---

## Step 7: Expose for Demo (Gradio Tunnel)

For the hackathon demo, expose your AMD cloud app publicly:

```bash
# Option A: Gradio's built-in share (easiest)
# In app.py, set: demo.launch(share=True)
# This creates a *.gradio.live URL automatically

# Option B: ngrok tunnel
pip install pyngrok
ngrok http 7860
```

---

## Credit Usage Estimate

| Resource | Est. Usage | Cost |
|---|---|---|
| MI300X instance (10 days) | ~$40-60 | From credits |
| Storage (100GB) | ~$5 | From credits |
| Model downloads | Free | HuggingFace |
| **Total** | **~$50-65** | **Within $100 credits** |

**Tip:** Stop the instance when not using it to preserve credits. Use `screen` or `tmux` to keep processes running.

```bash
# Keep vLLM server running after SSH disconnect
screen -S vllm
python -m vllm.entrypoints.openai.api_server ...
# Ctrl+A, D to detach
```

---

## Verify Everything Works

```python
# test_amd_setup.py
from config import call_amd_llm
from transformers import pipeline

def test_llm():
    response = call_amd_llm(
        prompt="Say hello in one sentence.",
        system="You are a helpful assistant."
    )
    print(f"LLM OK: {response}")

def test_emotion_model():
    clf = pipeline(
        "text-classification",
        model="j-hartmann/emotion-english-distilroberta-base",
        top_k=None,
        device=0
    )
    result = clf("I feel really sad and hopeless today.")
    print(f"Emotion OK: {result}")

if __name__ == "__main__":
    test_llm()
    test_emotion_model()
    print("\n✅ All AMD setup tests passed!")
```

---

## Troubleshooting

| Issue | Fix |
|---|---|
| `rocm-smi: command not found` | ROCm not installed. Run: `sudo apt install rocm` |
| `CUDA out of memory` | Add `--gpu-memory-utilization 0.8` to vLLM flags |
| `Model download fails` | Set HF token: `huggingface-cli login` |
| `vLLM import error` | Ensure PyTorch ROCm version matches: `python -c "import torch; print(torch.version.hip)"` |
| `Connection refused on port 8000` | vLLM crashed. Check: `screen -r vllm` for errors |
