import time
from src.asr.streaming_asr import StreamingASR
from src.router.router import ModelRouter
from src.llm.inference import LLMInference
from src.tts.piper_tts import PiperTTS

class VoicePipeline:
    def __init__(self):
        print("Initializing voice pipeline...")
         # Speech Recognition
        self.asr = StreamingASR()
        # Model Router
        self.router = ModelRouter()
        # LLM Inference
        self.llm = LLMInference()
        # Text to speech
        self.tts = PiperTTS()
    def process_text(self,text:str) -> str:
        start = time.time()
        model_name = self.router.route(text)
        response = self.llm.generate(prompt = text,
                                     model = model_name)
        latency = time.time() - start
        print(f"LLM latency : {latency:.2f}s")
        return response
    def run(self):
        print("Speak into the microphone.\n")
        self.asr.start_microphone()
        try :
            for text in self.asr.transcribe_stream():
                print("\nUser",text)
                response= self.process_text(text)
                print("Assistant:",response)
                self.tts.speak(response)
        except KeyboardInterrupt:
            print("\nStopping Pipeline")
            self.asr.stop_microphone()

if __name__ == "__main__":
    pipeline = VoicePipeline()
    
    pipeline.run()