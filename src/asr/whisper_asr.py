import time
from typing import List,Dict
from faster_whisper import WhisperModel
class WhisperASR:
    def __init__(
            self,
            model_size :str = "small",
            device : str = 'cpu',
            compute_type : str = "int8"
):
        print(f"Loading Whisper model: {model_size}")
        start = time.time()
        self.model = WhisperModel(
            model_size,
            device = device,
            compute_type = compute_type
        )
        load_time = time.time()-start
        print(f"Whisper loaded in {load_time:.2f} seconds")
    def transcribe(self,audio_path:str):
        start = time.time()
        segments,info = self.model.transcribe(
            audio_path,
            beam_size = 5
        )
        segment_list = []
        transcription = ""
        for segment in segments:
            transcription += segment.text + " "
            segment_list.append({"start":segment.start,
                                 "end"  : segment.end,
                                 "text" : segment.text})
        latency = time.time()-start

        return {"text"   : transcription.strip(),
                "segments" : segment_list,
                "language" : info.language,
                "latency"  : latency}
        
    def stream_transcribe(self,audio_path:str):
        segments, _ = self.model.transcribe(audio_path)

        for segment in segments:
            yield segment.text

if __name__ == "__main__" :
    asr = WhisperASR(model_size = "small",
                     device     = "cpu")
    result = asr.transcribe("src/asr/call_20_0.wav")
    print("\nTranscription:")
    print(result["text"])
    print("\nLatency:")
    print(result["latency"],'seconds')






