import asyncio
import os
import sys
import threading
from queue import Queue

source_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if source_dir not in sys.path:
    sys.path.append(source_dir)

import json

import torch
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

from domain.abstract_llm import AbstractLLM


class TransformersLLM(AbstractLLM):
    """
    Implementation of LLM Abstract Class using Hugging Face Transformers.
    Attributes:
    - persona: Text stating the persona of the LLM
    - general_instruction: General instructions for the LLM
    - model: Actual LLM model loaded from Hugging Face
    - tokenizer: Tokenizer for the model
    - config: Configuration dictionary loaded from config.json
    - conversation_history: List maintaining the conversation history

    Methods:
    - _load_backup_memory: Load conversation history from a backup file.
    - _update_memory: Update conversation history and backup with new user input and AI response.
    - send_message_to_websocket: Send messages to a WebSocket server for real-time monitoring.
    - _generate: Generate text based on a given prompt.
    - full_process: Full process to generate a response and send it to the WebSocket.
    """

    def __init__(self, stop_event: threading.Event, debug: bool = False) -> None:
        super().__init__()
        config_path = os.path.join(os.path.dirname(__file__), "config.json")
        persona_path = os.path.join(os.path.dirname(__file__), "persona.txt")
        general_instruction_path = os.path.join(os.path.dirname(__file__), "general_instruction.txt")
        backup_memory_path = os.path.join(os.path.dirname(__file__), "memory.json")

        with open(config_path, "r") as f:
            self.config = json.load(f)
        with open(persona_path, "r") as f:
            self.persona = f.read().strip()
        with open(general_instruction_path, "r") as f:
            self.general_instruction = f.read().strip()

        model_name = self.config.get("model_name", "meta-llama/Llama-3.1-8B-Instruct")
        is_half = self.config.get("is_half", True)
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.float16,
        )
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name,
            device_map="auto",
            torch_dtype=torch.float16 if is_half else torch.float32,
            quantization_config=bnb_config
        )
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model.eval()

        self.conversation_history = self._load_backup_memory(backup_memory_path)
        if self.conversation_history is None:
            self.conversation_history = [
                {"role": "system", "content": f"{self.general_instruction}\n{self.persona}"}
            ]

        self.stop_event = stop_event

        self.debug = debug

    async def _send_message_to_websocket(self, message: str) -> None:
        """
        Sends a message to the WebSocket server for real-time monitoring.

        Params:
            message: The message string to send.
        """
        import websockets
        async def send():
            uri = "ws://localhost:8765"
            try:
                async with websockets.connect(uri) as websocket:
                    await websocket.send(message)
            except OSError:
                print("\n")
                print("Error: WebSocket is not open")
                print("\n")
            except Exception as e:
                print(f"Error: An Uncaught error has occured in send_message_to_websocket: {e}")

        await send()

    def _generate(self, prompt: str) -> str:
        """
        Generate text based on the provided prompt.
        """
        pipeline = transformers.pipeline(
            "text-generation",
            model=self.model,
            tokenizer=self.tokenizer,
            model_kwargs={"torch_dtype": torch.bfloat16},
            device_map="auto",
        )
        messages = self.conversation_history + [
            {"role": "user", "content": f"[USER] {prompt}"}
        ]
        outputs = pipeline(
            messages
        )
        response = outputs[0]['generated_text'][-1]['content']

        return response

    def _update_memory(self, user_input: str, ai_response: str) -> None:
        """
        Update the conversation history and backup memory with latest responses.

        Params:
            user_input: The latest input from the user.
            ai_response: The latest response from the AI.
        """
        self.conversation_history.append({"role": "user", "content": user_input})
        self.conversation_history.append({"role": "assistant", "content": ai_response})
        with open("src/interface_adapter/llm/memory.json", "w") as f:
            json.dump(self.conversation_history, f)

    def _load_backup_memory(self, backup_memory_path: str) -> list[str] | None:
        """
        Load conversation history from a backup file.

        Params:
            backup_memory_path: Path to the backup file.
        """
        if os.path.exists(backup_memory_path):
            with open(backup_memory_path, "r") as f:
                conversation_history = json.load(f)
                return conversation_history
        else:
            print(f"Backup file {backup_memory_path} does not exist.")
        return None
    
    async def full_process(self, prompt: str) -> str:
        """
        Full process to generate a response and send it to the WebSocket.
        """
        loop = asyncio.get_event_loop()
        response = await loop.run_in_executor(None, self._generate, prompt)
        self._update_memory(prompt, response)
        await self._send_message_to_websocket(response)
        return response

    async def start(self, user_input_queue: Queue, llm_messages_queue: Queue) -> None:
        """
        Start any necessary background tasks or threads for the LLM.

        :param user_input_queue: Queue for receiving user input messages.
        :param llm_messages_queue: Queue for sending LLM output messages.
        :param stop_event: Event to signal when to stop the LLM.
        """
        while not self.stop_event.is_set():
            if not user_input_queue.empty():
                if self.debug:
                    print("LLM Message Generating...")
                prompt = user_input_queue.get()
                response = await self.full_process(prompt)
                llm_messages_queue.put(response)
            else:
                await asyncio.sleep(0.1)
        else:
            print("LLM Thread Stopped")
            return
