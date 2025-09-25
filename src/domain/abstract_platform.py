from abc import ABC, abstractmethod
from queue import Queue


class AbstractPlatform(ABC):
    """
    This class is the lowest level class in the user audio input to AI audio output pipeline.
    This class serves as an interface for users to input audio and for the AI to output audio.
    The implementation of this class should be specific to different audio platforms (e.g., Discord, Telegram, etc.).
    """
    @abstractmethod
    def listen(self, user_input_queue: Queue) -> None:
        """
        This should get the user's audio input and add it to the user_input_queue.
        """
        raise NotImplementedError("Method Listen not Implemented.")

    @abstractmethod
    def speak(self, volume_queue: Queue, llm_queue: Queue) -> None:
        """
        This method should be implemented to output audio to the user.
        
        Params:
            volume_queue (Queue): A queue to put the volume of the audio being played. To be read for Live2D models
            llm_queue (Queue): A queue to get the latest LLM message for synchronization with the audio output.
        """
        raise NotImplementedError("Method Speak not Implemented.")