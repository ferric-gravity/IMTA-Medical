import time
import requests
from typing import Dict


class LLMInference:

    def __init__(
        self,
        server_url: str = "http://localhost:8000/v1/completions",
        temperature: float = 0.2,
        max_tokens: int = 200
    ):
        self.server_url = server_url
        self.temperature = temperature
        self.max_tokens = max_tokens

        print("LLM Inference client initialized")

    def build_prompt(self, user_input: str) -> str:
        system_prompt = """
You are a medical triage assistant.

Your job is to provide immediate first-aid guidance
for emergencies until professional help arrives.

Rules:
- Be concise
- Provide actionable instructions
- Prioritize safety
"""

        return f"{system_prompt}\n\nUser: {user_input}\nAssistant:"

    def generate(self, prompt, model):

     payload = {
        "model": model,
        "prompt": prompt,
        "max_tokens": 200,
        "temperature": 0.2
    }

     try:
        response = requests.post(
            self.server_url,
            json=payload
        )

        result = response.json()

        return result["choices"][0]["text"]

     except Exception as e:
         print("LLM error:", e)
         return "I'm sorry but I couldn't process that request"

if __name__ == "__main__":

    llm = LLMInference()

    prompt = "My father has chest pain and trouble breathing"

    response = llm.generate(
        prompt=prompt,
        model="mistral-7b"
    )

    print("\nResponse:")
    print(response)