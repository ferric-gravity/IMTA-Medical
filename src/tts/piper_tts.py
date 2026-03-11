import subprocess
import tempfile
import os
import sounddevice as sd
import soundfile as sf
class PiperTTS:
    def __init__(self,
                model_path: str = "models/piper/en_US-lessac-medium.onnx",
                 config_path: str = "models/piper/en_US-lessac-medium.onnx.json"):
        self.model_path = model_path
        self.configure_path = config_path
        print("Piper TTS Initialized")
        
    def synthesize(self, text: str) -> str:

        output_path = "temp_tts.wav"

        command = [
        "piper",
        "--model", self.model_path,
        "--output_file", output_path
        ]

        process = subprocess.Popen(
        command,
        stdin=subprocess.PIPE,
        text=True
        )

        process.communicate(text)

        return output_path
    
    def play_audio(self,audio_path:str):
        audio,samplerate = sf.read(audio_path)
        sd.play(audio,samplerate)
        sd.wait()
    def speak(self,text:str):
        print("Generating speech...")
        audio_file = self.synthesize(text)
        self.play_audio(audio_file)

        try:
            os.remove(audio_file)
        except:
            pass

if __name__ == "__main__":

    tts = PiperTTS()

    test_text = "Call emergency services immediately. Keep the person calm."

    tts.speak(test_text)     