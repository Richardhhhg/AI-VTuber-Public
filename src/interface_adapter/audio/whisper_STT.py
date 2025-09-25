import os
import sys

domain_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "domain"))
sys.path.append(domain_dir)

import whisper
from abstract_STT import AbstractSTT

INPUT_PATH = os.path.abspath(os.path.join(os.path.dirname(__file__), "input", "input.wav"))

class WhisperSTT(AbstractSTT):
    """
    Speech to Text class for converting audio to text

    Attributes:
        model: Model name from openai whisper
    """
    def __init__(self, model:str="base"):
        self.model = whisper.load_model(model)

    def transcribe(self, input_path: str=INPUT_PATH) -> str:
        """
        Transcribes the audio to text

        Params:
            audio (str): The path to the audio file to transcribe.
        Returns:
            str: The transcribed text from the audio data.
        """
        result = self.model.transcribe(INPUT_PATH)
        return result["text"]
    

if __name__ == "__main__":
    """
    Example usage of STT using test audio
    """
    import json
    with open(os.path.join(os.path.dirname(__file__), "configs", "STT_config.json"), "r") as f:
        config = json.load(f)
    test_audio = os.path.join(os.path.dirname(__file__), "input", "test_audio.wav")
    speech_text = WhisperSTT(model=config["whisper_model"])
    print(speech_text.transcribe(test_audio))