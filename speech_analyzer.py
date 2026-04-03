import argparse
import math
import sys
import time

import numpy as np
import sounddevice as sd
from moonshine_voice import ModelArch, Transcriber, get_model_for_language

SAMPLE_RATE = 16000
CHANNELS = 1
PROGRESS_BAR_WIDTH = 20
IDEAL_RANGE_TEXT = "120-160 WPM"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Record speech, transcribe it offline, and report words per minute."
    )
    parser.add_argument(
        "--time",
        type=int,
        default=30,
        help="Recording duration in seconds (default: 30)",
    )
    args = parser.parse_args()

    if args.time <= 0:
        parser.error("--time must be greater than 0")

    return args


def build_progress_bar(elapsed: float, total: float) -> str:
    ratio = min(max(elapsed / total, 0.0), 1.0)
    filled = int(ratio * PROGRESS_BAR_WIDTH)
    empty = PROGRESS_BAR_WIDTH - filled
    elapsed_seconds = min(math.ceil(elapsed), int(total))
    return f"[{'█' * filled}{'░' * empty}] {elapsed_seconds}s / {int(total)}s"


def print_progress(elapsed: float, total: float) -> None:
    print(f"\r{build_progress_bar(elapsed, total)}", end="", flush=True)


def record_audio(duration_seconds: float) -> np.ndarray:
    chunks: list[np.ndarray] = []

    def callback(indata: np.ndarray, frames: int, callback_time, status) -> None:
        del frames, callback_time
        if status:
            print(f"\nAudio warning: {status}", file=sys.stderr)
        chunks.append(indata.copy())

    try:
        sd.check_input_settings(
            samplerate=SAMPLE_RATE,
            channels=CHANNELS,
            dtype="float32",
        )
    except Exception as exc:
        raise RuntimeError(f"Microphone is not ready: {exc}") from exc

    print(f"Recording for {int(duration_seconds)} seconds... speak now.")
    start_time = time.monotonic()

    try:
        with sd.InputStream(
            samplerate=SAMPLE_RATE,
            channels=CHANNELS,
            dtype="float32",
            callback=callback,
        ):
            while True:
                elapsed = time.monotonic() - start_time
                if elapsed >= duration_seconds:
                    break
                print_progress(elapsed, duration_seconds)
                time.sleep(0.1)
    except Exception as exc:
        raise RuntimeError(f"Recording failed: {exc}") from exc

    print_progress(duration_seconds, duration_seconds)
    print()

    if not chunks:
        return np.array([], dtype=np.float32)

    return np.concatenate(chunks, axis=0).reshape(-1).astype(np.float32)


def get_duration_seconds(audio: np.ndarray) -> float:
    if audio.size == 0:
        return 0.0
    return len(audio) / SAMPLE_RATE


def format_duration(duration_seconds: float) -> str:
    rounded = round(duration_seconds, 1)
    if rounded.is_integer():
        return f"{int(rounded)}s"
    return f"{rounded:.1f}s"


def transcribe_audio(audio: np.ndarray) -> str:
    if audio.size == 0:
        return ""

    try:
        model_path, model_arch = get_model_for_language("en", ModelArch.TINY)
        with Transcriber(model_path=model_path, model_arch=model_arch) as transcriber:
            transcript = transcriber.transcribe_without_streaming(
                audio.tolist(),
                sample_rate=SAMPLE_RATE,
            )
    except Exception as exc:
        raise RuntimeError(f"Transcription failed: {exc}") from exc

    lines = [line.text.strip() for line in transcript.lines if line.text.strip()]
    return " ".join(lines)


def normalize_transcript(transcript: str) -> str:
    return " ".join(transcript.strip().split())


def count_words(transcript: str) -> int:
    if not transcript.strip():
        return 0
    return len(transcript.strip().split())


def calculate_wpm(word_count: int, duration_seconds: float) -> int:
    minutes = duration_seconds / 60
    if minutes == 0:
        return 0
    return round(word_count / minutes)


def get_verdict(wpm: int) -> str:
    if wpm == 0:
        return "No speech detected. Try again and aim for 120-160 WPM."
    if wpm < 100:
        return f"Too slow. Aim for {IDEAL_RANGE_TEXT}."
    if wpm <= 120:
        return f"Slightly slow. Aim for {IDEAL_RANGE_TEXT}."
    if wpm <= 160:
        return "Ideal. Nice pace."
    if wpm <= 200:
        return f"Slightly fast. Aim for {IDEAL_RANGE_TEXT}."
    return f"Too fast! Aim for {IDEAL_RANGE_TEXT}."


def print_results(
    transcript: str, word_count: int, duration_seconds: float, wpm: int
) -> None:
    safe_transcript = transcript if transcript else "(no speech detected)"

    print("\n--- Results ---")
    print(f'Transcript : "{safe_transcript}"')
    print(f"Words      : {word_count}")
    print(f"Duration   : {format_duration(duration_seconds)}")
    print(f"WPM        : {wpm}")
    print(f"Verdict    : {get_verdict(wpm)}")


def main() -> int:
    args = parse_args()

    try:
        audio = record_audio(args.time)
        print("\nTranscribing...\n")
        transcript = transcribe_audio(audio)
    except RuntimeError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    transcript = normalize_transcript(transcript)
    actual_duration_seconds = get_duration_seconds(audio)
    word_count = count_words(transcript)
    wpm = calculate_wpm(word_count, actual_duration_seconds)
    print_results(transcript, word_count, actual_duration_seconds, wpm)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
