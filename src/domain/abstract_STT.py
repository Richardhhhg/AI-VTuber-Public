from abc import ABC, abstractmethod

from constants.constants import AUDIO_INPUT_PATH


class AbstractSTT(ABC):
    """
    Abstract base class for Speech-to-Text (STT) implementations.
    """

    @abstractmethod
    def transcribe(self, audio_path: str=AUDIO_INPUT_PATH) -> str:
        """
        Reads audio data from some file and returns the transcribed text.

        Params:
            audio_path (str): The path to the audio file to transcribe.

        Returns:
            str: The transcribed text from the audio data.
        """
        pass