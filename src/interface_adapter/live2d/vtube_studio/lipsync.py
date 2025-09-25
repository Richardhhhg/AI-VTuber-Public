import asyncio
import json
import os
import threading
from queue import Queue

import websockets
from dotenv import load_dotenv

env_path = os.path.join(os.path.dirname(__file__), "..", "..", "..", "..", "secrets.env")
load_dotenv(dotenv_path=env_path)
VTUBE_STUDIO_TOKEN = os.getenv("VTUBE_STUDIO_TOKEN")

AUDIO_PATH = os.path.join(os.path.dirname(os.path.dirname(__file__)), "audio", "output", "output.wav")
SCALE = 2.0

class VTubeStudioClient:
    """
    This class is responsible for animating the Live2D model in Vtube Studio
    """
    def __init__(self, stop_event: threading.Event, uri="ws://localhost:8001", debug: bool = False):
        self.uri = uri
        self.websocket = None
        self.LIPSYNC_PARAMETER_ID = "MouthOpen"
        self.stop_event = stop_event
        self.debug = debug

    async def connect(self):
        self.websocket = await websockets.connect(self.uri)
        await self.authenticate()

    async def authenticate(self):
        auth_request = {
            "apiName": "VTubeStudioPublicAPI",
            "apiVersion": "1.0",
            "requestID": "auth_request",
            "messageType": "AuthenticationRequest",
            "data": {
                "pluginName": "AI Vtuber",
                "pluginDeveloper": "rhhg",
                "authenticationToken": VTUBE_STUDIO_TOKEN
            }
        }
        try:
            await self.websocket.send(json.dumps(auth_request))
            response = await self.websocket.recv()
            print("VTube Studio Authentication response:", response)
        except Exception as e:
            print("Error during authentication:", e)

    async def __send_mouth_open_one_message(self, volume_queue: Queue):
        while not self.stop_event.is_set():
            try:
                value = await asyncio.get_running_loop().run_in_executor(None, volume_queue.get)
                if value is None:
                    break

                if self.websocket:
                    request = {
                        "apiName": "VTubeStudioPublicAPI",
                        "apiVersion": "1.0",
                        "requestID": "mouth_open",
                        "messageType": "InjectParameterDataRequest",
                        "data": {
                            "faceFound": True,
                            "parameterValues": [{
                                "id": self.LIPSYNC_PARAMETER_ID,
                                "value": float(min(1.0, value * SCALE))
                            }]
                        }
                    }
                    await self.websocket.send(json.dumps(request))
                    await self.websocket.recv()
            except websockets.exceptions.ConnectionClosedError as e:
                print("Error with websocket: ", e)
                print("WebSocket connection closed, reconnecting...")
                await self.connect()
        else:
            return
        close_request = {
            "apiName": "VTubeStudioPublicAPI",
            "apiVersion": "1.0",
            "requestID": "mouth_open",
            "messageType": "InjectParameterDataRequest",
            "data": {
                "faceFound": True,
                "parameterValues": [{
                    "id": self.LIPSYNC_PARAMETER_ID,
                    "value": 0.0
                }]
            }
        }
        await self.websocket.send(json.dumps(close_request))
        await self.websocket.recv()

    async def send_mouth_open(self, volume_queue: Queue) -> None:
        while not self.stop_event.is_set():
            if not volume_queue.empty():
                await self.__send_mouth_open_one_message(volume_queue)
            else:
                await asyncio.sleep(0.1) # TODO: This adds latency, find a better way to wait for new messages
        else:
            print("Lip Sync Thread Stopped")
            return