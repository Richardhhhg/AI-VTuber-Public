from abc import ABC, abstractmethod


class AbstractTTS(ABC):
    """
    Abstract base class for TTS (Text-to-Speech) implementations.
    """
    @abstractmethod
    def __init__(self) -> None:
        raise NotImplementedError("Audio Init not implemented")

    @abstractmethod
    def synthesize(self, text: str) -> bytes:
        """
        Synthesize speech from the provided text.
        Creates a .wav file with the synthesized audio.

        Params:
            text: The input text to synthesize.
            kwargs: Additional parameters for synthesis.
        Returns:
            None
        """
        raise NotImplementedError("Synthesize Not Implemented")