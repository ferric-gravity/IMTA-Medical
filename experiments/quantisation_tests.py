"""
quantization_tests.py

Experiments for evaluating quantized LLM models.

Compares:
- FP16 baseline
- 8-bit quantization
- 4-bit quantization

Measures:
- memory usage
- inference latency
- basic output sanity
"""

import time
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig


class QuantizationExperiment:

    def __init__(self, model_name="microsoft/phi-3-mini-4k-instruct"):
        self.model_name = model_name

    def load_model(self, quantization=None):

        print(f"\nLoading model with quantization: {quantization}")

        tokenizer = AutoTokenizer.from_pretrained(self.model_name)

        if quantization == "4bit":

            quant_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_compute_dtype=torch.float16
            )

        elif quantization == "8bit":

            quant_config = BitsAndBytesConfig(
                load_in_8bit=True
            )

        else:

            quant_config = None

        model = AutoModelForCausalLM.from_pretrained(
            self.model_name,
            device_map="auto",
            quantization_config=quant_config
        )

        return tokenizer, model

    def run_inference(self, tokenizer, model, prompt):

        inputs = tokenizer(prompt, return_tensors="pt").to(model.device)

        start = time.time()

        outputs = model.generate(
            **inputs,
            max_new_tokens=100
        )

        latency = time.time() - start

        response = tokenizer.decode(outputs[0], skip_special_tokens=True)

        return latency, response

    def run_test(self, quantization):

        tokenizer, model = self.load_model(quantization)

        prompt = """
User: My father has chest pain and trouble breathing.
Give immediate first aid instructions.
Assistant:
"""

        latency, response = self.run_inference(tokenizer, model, prompt)

        memory = torch.cuda.memory_allocated() / 1e9 if torch.cuda.is_available() else 0

        print("\nResult")
        print("Latency:", round(latency, 3), "seconds")
        print("GPU Memory:", round(memory, 2), "GB")
        print("Response Preview:", response[:200])

    def run_all(self):

        configs = [
            None,
            "8bit",
            "4bit"
        ]

        for config in configs:

            self.run_test(config)


if __name__ == "__main__":

    experiment = QuantizationExperiment()

    experiment.run_all()