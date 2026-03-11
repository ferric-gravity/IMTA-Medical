"""
latency_benchmark.py

Benchmark the performance of the voice triage system.

Measures:
- ASR latency
- LLM inference latency
- End-to-end pipeline latency
- latency distribution (p50, p95)
"""

import time
import statistics
from typing import List

from src.asr.whisper_asr import WhisperASR
from src.router.router import ModelRouter
from src.llm.inference import LLMInference


class LatencyBenchmark:

    def __init__(self):

        print("Initializing benchmark components...")

        self.asr = WhisperASR(
            model_size="small",
            device="cpu"
        )

        self.router = ModelRouter()

        self.llm = LLMInference()

    def run_single_test(self, audio_file: str):

        result = {}

        # ASR
        start = time.time()

        transcription = self.asr.transcribe(audio_file)

        asr_latency = time.time() - start

        text = transcription["text"]

        result["asr_latency"] = asr_latency

        # Routing
        model = self.router.route(text)

        # LLM
        start = time.time()

        response = self.llm.generate(text, model)

        llm_latency = time.time() - start

        result["llm_latency"] = llm_latency

        # total
        result["total_latency"] = asr_latency + llm_latency

        return result

    def run_benchmark(self, audio_file: str, runs: int = 10):

        asr_latencies: List[float] = []
        llm_latencies: List[float] = []
        total_latencies: List[float] = []

        print("\nRunning benchmark...\n")

        for i in range(runs):

            print(f"Run {i+1}/{runs}")

            result = self.run_single_test(audio_file)

            asr_latencies.append(result["asr_latency"])
            llm_latencies.append(result["llm_latency"])
            total_latencies.append(result["total_latency"])

        print("\nBenchmark Results\n")

        self.print_stats("ASR", asr_latencies)
        self.print_stats("LLM", llm_latencies)
        self.print_stats("TOTAL", total_latencies)

    def print_stats(self, name: str, values: List[float]):

        p50 = statistics.median(values)
        p95 = sorted(values)[int(len(values) * 0.95) - 1]
        avg = statistics.mean(values)

        print(f"{name} Latency")
        print(f"Average: {avg:.3f}s")
        print(f"p50: {p50:.3f}s")
        print(f"p95: {p95:.3f}s")
        print()


if __name__ == "__main__":

    benchmark = LatencyBenchmark()

    benchmark.run_benchmark(
        audio_file="samples/chest_pain.wav",
        runs=5
    )