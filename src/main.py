import asyncio
import os
import sys
from time import sleep

this_dir = os.path.dirname(os.path.abspath(__file__))
print(this_dir)
sys.path.append(this_dir)

import threading
from queue import Queue

import numpy as np
import sounddevice as sd

from domain.abstract_llm import AbstractLLM
from domain.abstract_platform import AbstractPlatform
from frameworks_drivers.websockets import websocket_server
from interface_adapter.audio.SoVITS_TTS import SoVITS_TTS
from interface_adapter.audio_platform.base_platform import BasePlatform
from interface_adapter.live2d.vtube_studio.lipsync import VTubeStudioClient
from interface_adapter.llm.transformers_llm import TransformersLLM

DEFAULT_SAMPLE_RATE = 33000

volume_queue = Queue()
llm_messages_queue = Queue()
user_input_queue = Queue()
audio_output_queue = Queue()

listen_thread = None
speak_thread = None
llm_thread = None
lipsync_thread = None
websocket_thread = None

stop_event = threading.Event()

async def vtube_studio_routine(vtube_client: VTubeStudioClient, volume_queue: Queue) -> None:
    """
    Function for the events of the VTube Studio Thread
    """
    await vtube_client.connect()
    print("Connected to VTube Studio")

    await vtube_client.send_mouth_open(volume_queue)

def start_websocket_server():
    """
    Starts the websocket server in a separate thread.
    """
    global websocket_thread
    websocket_thread = threading.Thread(target=asyncio.run, args=(websocket_server.main(stop_event=stop_event),), daemon=True)
    websocket_thread.start()
    print("WebSocket server started.")

def start_listening_thread(platform: AbstractPlatform) -> None:
    """
    Starts thread for listening to user input.
    After receiving user input, puts it into the user_input_queue.
    """
    global listen_thread
    listen_thread = threading.Thread(target=platform.listen, args=(user_input_queue,))
    listen_thread.start()
    print("Listening thread started.")

def start_speaking_thread(platform: AbstractPlatform) -> None:
    """
    Starts thread for speaking messages.
    """
    global speak_thread
    speak_thread = threading.Thread(target=platform.speak, args=(volume_queue, llm_messages_queue), daemon=True)
    speak_thread.start()
    print("Speaking thread started.")

def start_llm_thread(llm: AbstractLLM) -> None:
    """
    Starts thread for processing messages with the LLM.
    """
    global llm_thread
    llm_thread = threading.Thread(target=asyncio.run, args=(llm.start(user_input_queue, llm_messages_queue),))
    llm_thread.start()
    print("LLM thread started.")

def start_vtube_thread(vtube_client: VTubeStudioClient) -> None:
    """
    Starts thread for the VTube Studio client to handle vtuber model animations.
    """
    global lipsync_thread
    lipsync_thread = threading.Thread(target=asyncio.run, args=(vtube_studio_routine(vtube_client, volume_queue),))
    lipsync_thread.start()
    print("VTube Studio thread started.")

def play_intro_audio() -> None:
    """
    Plays Luna Loadup Intro Audio
    """

    print("Playing intro audio...")
    tts = SoVITS_TTS()
    start_audio = np.frombuffer(tts.synthesize("Luna is now online! Proceed with caution."), dtype=np.int16)
    sd.play(start_audio, samplerate=DEFAULT_SAMPLE_RATE)

def main():
    try:
        platform = BasePlatform(debug=True, stop_event=stop_event)
        llm = TransformersLLM(debug=True, stop_event=stop_event)
        vtube_client = VTubeStudioClient(debug=True, stop_event=stop_event)

        start_websocket_server()
        start_listening_thread(platform)
        start_speaking_thread(platform)
        start_llm_thread(llm)
        start_vtube_thread(vtube_client)

        play_intro_audio()

        while not stop_event.is_set():
            sleep(0.1)

    except KeyboardInterrupt:
        stop_event.set()
        print("Keyboard interrupt received, stopping threads...")
        listen_thread.join()
        speak_thread.join()
        llm_thread.join()
        lipsync_thread.join()
        websocket_thread.join()

if __name__ == "__main__":
    main()