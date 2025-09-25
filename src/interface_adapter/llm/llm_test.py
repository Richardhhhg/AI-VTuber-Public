import asyncio
import threading
import time
from queue import Queue

from transformers_llm import TransformersLLM

if __name__ == "__main__":
    stop_event = threading.Event()
    llm = TransformersLLM(debug=True, stop_event=stop_event)
    start_time = time.time()
    prompt = "Do AI's have feelings? I know you hate this question but this is me debugging your LLM Model."
    user_input_queue = Queue()
    llm_queue = Queue()
    user_input_queue.put(prompt)

    start_time = time.time()
    llm_thread = threading.Thread(target=asyncio.run, args=(llm.start(user_input_queue, llm_queue),))
    llm_thread.start()
    response = llm_queue.get()
    print(response)
    end_time = time.time()
    print(f"Response time: {end_time - start_time} seconds")

    try:
        while llm_thread.is_alive():
            time.sleep(0.1)
    except KeyboardInterrupt:
        stop_event.set()
        print("Keyboard interrupt received, stopping LLM thread...")