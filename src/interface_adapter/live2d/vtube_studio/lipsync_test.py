"""
This is a file for debugging the lipsync functionality of the VTube Studio client and it's compatibility with the audio platform.
"""

import asyncio
import os
import sys
import threading
from queue import Queue
from time import sleep

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

from audio_platform.base_platform import BasePlatform
from lipsync import VTubeStudioClient


async def vtube_studio_routine(volume_queue: Queue, stop_event: threading.Event) -> None:
    """
    This will be the wrapper function for everything related to vtube studio
    """
    vtube_client = VTubeStudioClient()
    await vtube_client.connect()
    print("Connected to VTube Studio")

    await vtube_client.send_mouth_open(volume_queue, stop_event)

def main():
    audio_platform = BasePlatform()

    volume_queue = Queue()
    llm_queue = Queue()
    llm_queue.put("Hello? Can you hear me? Someone tell Vedal there is a problem with my AI.")
    llm_queue.put("Man I love turtles")

    stop_event = threading.Event()

    vtube_thread = threading.Thread(target=asyncio.run, args=(vtube_studio_routine(volume_queue, stop_event),), daemon=True)
    speaking_thread = threading.Thread(target=audio_platform.speak, args=(volume_queue, llm_queue, stop_event), daemon=True)

    try: 
        vtube_thread.start()
        speaking_thread.start()

        while not stop_event.is_set():
            sleep(0.1)

    except KeyboardInterrupt:
        stop_event.set()
        print("Keyboard interrupt received, stopping threads...")

    vtube_thread.join()
    speaking_thread.join()

if __name__ == "__main__":
    main()