from abc import ABC, abstractmethod


class AbstractLLM(ABC):
    """
    Abstract base class for LLM (Large Language Model) implementations.

    Methods:
    - _generate: Abstract method to generate text based on a given prompt.
    - full_process: Abstract method to handle the full process of generating a response and sending response to any needed places.
    """

    @abstractmethod
    def _generate(self, prompt: str) -> str:
        """
        Generate text based on the provided prompt.

        :param prompt: The input text to generate a response for.
        :return: Generated text as a string.
        """
        raise NotImplementedError("Method _generate() must be implemented in subclasses.")

    @abstractmethod
    async def full_process(self, prompt: str) -> str:
        """
        Full process to generate a response and conduct any additional actions.

        :param prompt: The input text to generate a response for.
        :return: Generated text as a string.
        """
        raise NotImplementedError("Method full_process() must be implemented in subclasses.")
    
    @abstractmethod
    async def start(self, user_input_queue, llm_messages_queue):
        """
        Start any necessary background tasks or threads for the LLM.

        :param user_input_queue: Queue for receiving user input messages.
        :param llm_messages_queue: Queue for sending LLM output messages.
        """
        raise NotImplementedError("Method start() must be implemented in subclasses.")