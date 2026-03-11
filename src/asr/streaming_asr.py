import queue
import threading
import time
from typing import Generator
import numpy as np
import sounddevice as sd
from faster_whisper import WhisperModel

class StreamingASR:
    def __init__(
            self,
            model_size : str = "small",
            device : str = "cpu",
            compute_type : str = "int8",
            sample_rate : int = 16000,
            chunk_duration : float = 2.0,
            ):
        self.model = WhisperModel(
            model_size, 
            device = device,
            compute_type = compute_type)  
        self.sample_rate = sample_rate
        self.chunk_duration = chunk_duration
        self.audio_queue = queue.Queue()

        self.chunk_samples = int(sample_rate*chunk_duration)

        print("Streaming ASR Ready")
    def _audio_callback(self,indata,frames,time_info,status):
        if status :
            print(status)
        self.audio_queue.put(indata.copy())
    
    def start_microphone(self):
        self.stream = sd.InputStream(
            samplerate = self.sample_rate,
            channels = 1,
            callback = self._audio_callback)
        self.stream.start()
        print("Microphone Streaming Started")
    def stop_microphone(self):
        self.stream.stop()
        self.stream.close()
        print("Microphone Streaming stopped")
    def _collect_audio_chunk(self)->np.ndarray:
        frames = []
        collected = 0
        while collected < self.chunk_samples:
            data = self.audio_queue.get()
            frames.append(data)
            collected += len(data)
        audio_chunk = np.concatenate(frames,axis=0)
        return audio_chunk.flatten()
    def transcribe_stream(self) -> Generator[str,None,None]:
        while True:
            audio_chunk = self._collect_audio_chunk()
            start = time.time()
            segments , _ = self.model.transcribe(audio_chunk,beam_size=1)
            latency = time.time()-start
            for segment in segments :
                text = segment.text.strip()

                if text :
                    print(f"latency:{latency:.2f}s {text}")
                    yield text
if __name__ == "__main__":
    asr = StreamingASR(
        model_size="small",
        device="cpu"
    )

    asr.start_microphone()

    try:
        for text in asr.transcribe_stream():
            print("Detected:", text)

    except KeyboardInterrupt:
        asr.stop_microphone()
