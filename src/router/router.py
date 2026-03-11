import re
from typing import Dict

class ModelRouter:

    def __init__(self):

        # emergency keywords
        self.emergency_keywords = [
            "chest pain",
            "not breathing",
            "stroke",
            "heart attack",
            "choking",
            "unconscious"
        ]

        self.models = {
            "simple": "Qwen/Qwen2.5-3B-Instruct",
            "standard": "Qwen/Qwen2.5-3B-Instruct",
            "complex": "Qwen/Qwen2.5-3B-Instruct"
        }

    def detect_emergency(self, text):

        text = text.lower()

        for word in self.emergency_keywords:
            if word in text:
                return True

        return False

    def estimate_complexity(self, text):

        word_count = len(text.split())
        print(word_count)
        if word_count < 6:
            return "simple"
        elif word_count < 20:
            return "standard"
        else:
            return "complex"

    def route(self, text):

        if self.detect_emergency(text):
            print("Emergency detected → routing to complex model")
            return self.models["complex"]

        complexity = self.estimate_complexity(text)

        model = self.models[complexity]

        print(f"Router decision: {complexity} request → {model}")

        return model