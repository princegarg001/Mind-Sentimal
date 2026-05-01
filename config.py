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
