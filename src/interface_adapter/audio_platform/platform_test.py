import threading

from base_platform import BasePlatform

if __name__ == "__main__":
    """
    Testing usage. This should create user's input as audio/input/input.wav
    This should also play the audio output from audio/output/output.wav
    """
    from queue import Queue

    try:
        user_input_queue = Queue()
        volume_queue = Queue()
        llm_queue = Queue()
        stop_event = threading.Event()

        llm_queue.put("Hello? Can you hear me? Someone tell Vedal there is a problem with my AI.")

        platform = BasePlatform(debug=True, stop_event=stop_event)

        listen_thread = threading.Thread(target=platform.listen, args=(user_input_queue,))
        speak_thread = threading.Thread(target=platform.speak, args=(volume_queue, llm_queue))

        listen_thread.start()
        speak_thread.start()

    except KeyboardInterrupt:
        stop_event.set()

    listen_thread.join()
    speak_thread.join()

    print("User Input Queue:", user_input_queue.queue)