import os
import sys
import threading

source_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if source_dir not in sys.path:
    sys.path.append(source_dir)

import io
import time
import wave
from queue import Queue
from time import sleep

import numpy as np
import sounddevice as sd

from domain.abstract_platform import AbstractPlatform
from domain.abstract_STT import AbstractSTT
from domain.abstract_TTS import AbstractTTS
from interface_adapter.audio.SoVITS_TTS import SoVITS_TTS
from interface_adapter.audio.whisper_STT import WhisperSTT

TEST_OUTPUT_PATH = os.path.join(os.path.dirname(__file__), "..", "audio", "output", "test_audio.wav")
INPUT_PATH = os.path.join(os.path.dirname(__file__), "..", "audio", "input", "input.wav")

class BasePlatform(AbstractPlatform):
    def __init__(self, stop_event: threading.Event, debug: bool=False) -> None:
        self.sample_rate = 16000
        self.chunk_duration = 0.2
        self.silence_threshold = 700
        self.silence_duration = 3.0
        self.start_threshold = 1000
        self.stt: AbstractSTT = WhisperSTT()
        self.tts: AbstractTTS = SoVITS_TTS()

        self.stop_event = stop_event

        self.debug = debug

    def __listen_single_message(self, user_input_queue: Queue) -> None:
        sample_rate = self.sample_rate

        frames = []
        silence_start = None
        chunk_size = int(sample_rate * self.chunk_duration)

        try:
            with sd.InputStream(samplerate=sample_rate, channels=1, dtype='int16') as stream:
                print("\nListening for user input...")
                while not self.stop_event.is_set():
                    chunk, _ = stream.read(chunk_size)
                    chunk_np = np.frombuffer(chunk, dtype='int16')
                    volume = np.abs(chunk_np).mean()

                    if volume > self.start_threshold:
                        print("User input detected. Starting recording...")
                        frames.append(chunk)
                        break
                else:
                    return

                while not self.stop_event.is_set():
                    chunk, _ = stream.read(chunk_size)
                    chunk_np = np.frombuffer(chunk, dtype='int16')
                    volume = np.abs(chunk_np).mean()

                    frames.append(chunk)

                    if volume < self.silence_threshold:
                        if silence_start is None:
                            silence_start = time.time()
                        elif time.time() - silence_start > self.silence_duration:
                            print("Silence detected. Stopping recording.")
                            break
                    else:
                        silence_start = None
                else:
                    return

            # TODO: This implementation isn't great, should ideally pass audio bytes to the STT, but whisper doesn't support that currently
            with wave.open(INPUT_PATH, 'wb') as wf:
                wf.setnchannels(1)
                wf.setsampwidth(2)
                wf.setframerate(sample_rate)
                wf.writeframes(b''.join(frames))

            user_input_text = self.stt.transcribe(INPUT_PATH)
            user_input_queue.put(user_input_text)
            
            if self.debug:
                print(f"User Input: {user_input_text}\n")

        except sd.PortAudioError as e:
            print(f"Error during recording: {e}")
            return
    
        except Exception as e:
            print(f"An unexpected error occurred while recording: {e}")
            return

    def listen(self, user_input_queue: Queue) -> None:
        """
        Records audio from microphone when user input is detected
        and stops when silence is detected for silence_duration.
        Outputs .wav file in input_path.
        """
        while not self.stop_event.is_set():
            self.__listen_single_message(user_input_queue)
            sleep(0.1)
        else:
            print("Listen Thread Stopped")
            return

    def __speak_single_message(self, llm_message: str, volume_queue: Queue) -> None:
        if self.debug:
            print(f"LLM Message: {llm_message}\n")

        audio_output_data = self.tts.synthesize(llm_message)

        wf = wave.open(io.BytesIO(audio_output_data), 'rb')
        samplerate = wf.getframerate()
        channels = wf.getnchannels()
        remaining = wf.getnframes()

        # Plays this function for each frame in callback. Sends volume to volume_queue
        def callback(outdata, frames, time, status):
            nonlocal remaining

            to_write = min(frames, remaining)
            data = wf.readframes(to_write)
            remaining -= to_write

            audio = np.frombuffer(data, dtype=np.int16)

            if channels > 1:
                audio = audio.reshape(-1, channels)
            else:
                audio = audio.reshape(-1, 1)

            if to_write < frames:
                padded = np.zeros((frames, channels), dtype=np.int16)
                padded[:to_write] = audio
                outdata[:] = padded
            else:
                outdata[:] = audio

            if audio.size > 0:
                samples = audio.astype(np.float32) / 32768.0
                rms = np.sqrt(np.mean(samples**2))
                volume_queue.put(rms)

        with sd.OutputStream(
            channels=channels,
            samplerate=samplerate,
            dtype='int16',
            callback=callback,
            blocksize=1024
        ):
            sd.sleep(int(wf.getnframes() / samplerate * 1000) + 500)
        volume_queue.put(None)

    def speak(self, volume_queue: Queue, llm_queue: Queue) -> None:
        """
        Play the audio from bytes
        This implementation utilizes callback to read audio 
        one frame at a time, allowing for parallel processing.
        """
        while not self.stop_event.is_set():
            if llm_queue.empty():
                sleep(0.1)
                continue
            else:
                llm_message = llm_queue.get()
                self.__speak_single_message(llm_message, volume_queue)
        else:
            print("Speak Thread Stopped")
            return
