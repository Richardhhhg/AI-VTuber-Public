import asyncio
import threading

import websockets

clients = set()


clients_lock = asyncio.Lock()


async def handler(websocket):
    async with clients_lock:
        clients.add(websocket)
    try:
        async for message in websocket:
            async with clients_lock:
                clients_copy = set(clients)
            for client in clients_copy:
                if client != websocket:
                    await asyncio.gather(
                        *[client.send(message) for client in clients if client != websocket],
                        return_exceptions=True
                    )
    finally:
        async with clients_lock:
            clients.remove(websocket)

async def main(stop_event: threading.Event):
    async with websockets.serve(handler, "127.0.0.1", 8765) as server:
        print("WebSocket server running on ws://127.0.0.1:8765")
        
        while not stop_event.is_set():
            await asyncio.sleep(1)
        
        server.close()
        await server.wait_closed()

if __name__ == "__main__":
    asyncio.run(main())
