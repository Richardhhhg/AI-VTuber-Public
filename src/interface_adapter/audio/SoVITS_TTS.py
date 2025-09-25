import io
import json
import os
import sys

import soundfile as sf
import torch

domain_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "domain"))
gpt_sovits_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "GPT-SoVITS", "GPT_SoVITS"))
sys.path.append(gpt_sovits_dir)
sys.path.append(domain_dir)
sys.path.append(os.path.dirname(__file__))

from abstract_TTS import AbstractTTS  # noqa: E402
from TTS_infer_pack.TTS import TTS, TTS_Config  # noqa: E402

REF_AUDIO = None

ref_audio_path = os.path.join(os.path.dirname(__file__), "reference_audio", f"{REF_AUDIO}")

class SoVITS_TTS(AbstractTTS):
    """
    SoVITS TTS implementation for synthesizing speech from text.
    Inherits from AbstractTTS.
    """

    def __init__(self) -> None:
        """
        Initialize the SoVITS TTS instance with a TTS pipeline.
        """
        with open(os.path.join(os.path.dirname(__file__), "configs", "TTS_config.json"), "r") as f:
            config_data = json.load(f)

        gpt_path = os.path.join(gpt_sovits_dir, "pretrained_models", config_data["gpt_path"])
        sovits_path = os.path.join(gpt_sovits_dir, "pretrained_models", config_data["sovits_path"])
        config_path = os.path.join(gpt_sovits_dir, "configs", "tts_infer.yaml")

        device = "cuda" if torch.cuda.is_available() else "cpu"
        is_half = True if torch.cuda.is_available() else False

        tts_config = TTS_Config(config_path)
        tts_config.device = device
        tts_config.is_half = is_half
        tts_config.t2s_weights_path = gpt_path
        tts_config.vits_weights_path = sovits_path

        self.tts_pipeline = TTS(tts_config)

    def synthesize(self, text: str) -> bytes:
        """
        Synthesize speech from the provided text and save it as a .wav file.

        Params:
            text: The input text to synthesize.
            kwargs: Additional parameters for synthesis.
        Returns:
            None
        """
        inputs = {
            "text": text,
            "text_lang": "en",
            "ref_audio_path": ref_audio_path,
            "prompt_text": "Someone tell vedal there is a problem with my AI.",
            "prompt_lang": "en",
            "top_k": 5,
            "top_p": 1.0,
            "temperature": 1.0,
            "text_split_method": "cut0",
            "batch_size": 20,
            "speed_factor": 1.0,
            "split_bucket": True,
            "return_fragment": False,
            "fragment_interval": 0.3,
            "seed": 42,
            "parallel_infer": True,
            "repetition_penalty": 1.35,
            "sample_steps": 32,
            "super_sampling": False,
            }

        for idx, (sample_rate, audio) in enumerate(self.tts_pipeline.run(inputs)):
            buffer = io.BytesIO()
            sf.write(buffer, audio, sample_rate, format='WAV')
            buffer.seek(0)
            audio_bytes = buffer.read()
            return audio_bytes

if __name__ == "__main__":
    tts = SoVITS_TTS()
    import time
    start_time = time.time()
    audio_bytes = tts.synthesize("Hello? Does this audio work? Someone tell vedal there is a problem with my AI.")
    buffer = io.BytesIO(audio_bytes)
    data, samplerate = sf.read(buffer, dtype='float32')
    end_time = time.time()
    print(f"TTS Latency: {end_time - start_time} seconds")

    import sounddevice as sd
    sd.play(data, samplerate)
    sd.wait()