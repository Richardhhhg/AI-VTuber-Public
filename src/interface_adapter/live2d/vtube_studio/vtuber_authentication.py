import asyncio
import json

import websockets


async def obtain_authentication_token():
    """
    For Obtaining Authentication Token
    Should only be run once to get the token.
    """
    uri = "ws://127.0.0.1:8001"
    async with websockets.connect(uri) as websocket:
        # Step 1: Authenticate
        auth_request = {
            "apiName": "VTubeStudioPublicAPI",
            "apiVersion": "1.0",
            "requestID": "SomeID",
            "messageType": "AuthenticationTokenRequest",
            "data": {
                "pluginName": "AI Vtuber Test",
                "pluginDeveloper": "XxMegaBonkxX",
                "pluginIcon": ""
            }
        }
        await websocket.send(json.dumps(auth_request))
        response = await websocket.recv()
        print("Auth Response:", response)

if __name__ == "__main__":
    """
    Testing usage. This should connect to the VTube Studio WebSocket API and request an authentication token.
    """
    asyncio.run(obtain_authentication_token())