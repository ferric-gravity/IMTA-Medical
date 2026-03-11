"""
vllm_server.py

Utility script to launch a vLLM model server for local inference.

Responsibilities:
- Start a vLLM OpenAI-compatible API server
- Allow model selection
- Configure GPU / memory settings
"""

import subprocess
import argparse


class VLLMServerLauncher:

    def __init__(
        self,
        model_name: str,
        port: int = 8000,
        gpu_memory_utilization: float = 0.9,
        max_model_len: int = 4096
    ):

        self.model_name = model_name
        self.port = port
        self.gpu_memory_utilization = gpu_memory_utilization
        self.max_model_len = max_model_len

    def launch(self):

        command = [
            "python",
            "-m",
            "vllm.entrypoints.openai.api_server",
            "--model",
            self.model_name,
            "--port",
            str(self.port),
            "--gpu-memory-utilization",
            str(self.gpu_memory_utilization),
            "--max-model-len",
            str(self.max_model_len)
        ]

        print("\nStarting vLLM server")
        print("Model:", self.model_name)
        print("Port:", self.port)

        subprocess.run(command)


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--model",
        type=str,
        default="mistralai/Mistral-7B-Instruct"
    )

    parser.add_argument(
        "--port",
        type=int,
        default=8000
    )

    parser.add_argument(
        "--gpu_memory_utilization",
        type=float,
        default=0.9
    )

    args = parser.parse_args()

    launcher = VLLMServerLauncher(
        model_name=args.model,
        port=args.port,
        gpu_memory_utilization=args.gpu_memory_utilization
    )

    launcher.launch()


if __name__ == "__main__":
    main()