import argparse
import math
import shutil
import subprocess
import sys
import threading
import time
from collections import deque

import numpy as np
import sounddevice as sd
from moonshine_voice import ModelArch, Transcriber, get_model_for_language
from moonshine_voice.transcriber import TranscriptEventListener

SAMPLE_RATE = 16000
CHANNELS = 1
BLOCKSIZE = 1600
PROGRESS_BAR_WIDTH = 20
IDEAL_RANGE_TEXT = "120-160 WPM"
LIVE_UPDATE_EVERY = 5
LIVE_WINDOW_SECONDS = 10
LIVE_AVERAGE_WINDOWS = 6
LIVE_MODEL_ARCH = ModelArch.MEDIUM_STREAMING
TOO_FAST_WPM_THRESHOLD = 160
IMMEDIATE_ALERT_WPM_THRESHOLD = 200
ALERT_CONSECUTIVE_UPDATES = 2
ALERT_COOLDOWN_SECONDS = 15
NOTIFY_SEND_COMMAND = "notify-send"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Listen continuously and report your speaking speed in the terminal."
    )
    parser.add_argument(
        "--once",
        action="store_true",
        help="Run one fixed recording instead of live mode.",
    )
    parser.add_argument(
        "--time",
        type=int,
        default=30,
        help="Recording duration in seconds for --once mode (default: 30)",
    )
    parser.add_argument(
        "--update-every",
        type=int,
        default=LIVE_UPDATE_EVERY,
        help="How often live mode reports WPM in seconds (default: 5)",
    )
    parser.add_argument(
        "--window",
        type=int,
        default=LIVE_WINDOW_SECONDS,
        help="How many recent seconds live mode uses for current WPM (default: 10)",
    )
    args = parser.parse_args()

    if args.time <= 0:
        parser.error("--time must be greater than 0")
    if args.update_every <= 0:
        parser.error("--update-every must be greater than 0")
    if args.window <= 0:
        parser.error("--window must be greater than 0")
    if args.window < args.update_every:
        parser.error("--window must be greater than or equal to --update-every")

    return args


def build_progress_bar(elapsed: float, total: float) -> str:
    ratio = min(max(elapsed / total, 0.0), 1.0)
    filled = int(ratio * PROGRESS_BAR_WIDTH)
    empty = PROGRESS_BAR_WIDTH - filled
    elapsed_seconds = min(math.ceil(elapsed), int(total))
    return f"[{'█' * filled}{'░' * empty}] {elapsed_seconds}s / {int(total)}s"


def print_progress(elapsed: float, total: float) -> None:
    print(f"\r{build_progress_bar(elapsed, total)}", end="", flush=True)


def normalize_transcript(transcript: str) -> str:
    return " ".join(transcript.strip().split())


def count_words(transcript: str) -> int:
    if not transcript.strip():
        return 0
    return len(transcript.strip().split())


def calculate_wpm(word_count: int, duration_seconds: float) -> int:
    if duration_seconds <= 0:
        return 0
    minutes = duration_seconds / 60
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


def format_duration(duration_seconds: float) -> str:
    rounded = round(duration_seconds, 1)
    if rounded.is_integer():
        return f"{int(rounded)}s"
    return f"{rounded:.1f}s"


def ring_terminal_bell() -> None:
    print("\a", end="", flush=True)


def desktop_notifications_available() -> bool:
    return shutil.which(NOTIFY_SEND_COMMAND) is not None


def send_desktop_notification(title: str, body: str, urgent: bool = False) -> bool:
    if not desktop_notifications_available():
        return False

    command = [
        NOTIFY_SEND_COMMAND,
        "--app-name",
        "Speech Speed Analyzer",
        "--urgency",
        "critical" if urgent else "normal",
        title,
        body,
    ]

    try:
        result = subprocess.run(
            command,
            check=False,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
    except OSError:
        return False

    return result.returncode == 0


def should_ring_speed_alert(
    current_wpm: int,
    consecutive_fast_updates: int,
    elapsed_seconds: float,
    last_alert_at: float,
) -> bool:
    if elapsed_seconds - last_alert_at < ALERT_COOLDOWN_SECONDS:
        return False
    if current_wpm > IMMEDIATE_ALERT_WPM_THRESHOLD:
        return True
    return (
        current_wpm > TOO_FAST_WPM_THRESHOLD
        and consecutive_fast_updates >= ALERT_CONSECUTIVE_UPDATES
    )


def get_alert_text(current_wpm: int) -> str:
    if current_wpm > IMMEDIATE_ALERT_WPM_THRESHOLD:
        return "ALERT: way too fast"
    if current_wpm > TOO_FAST_WPM_THRESHOLD:
        return "ALERT: slow down"
    return ""


def send_speed_alert(current_wpm: int, average_wpm: int, latest_text: str) -> str:
    title = "Speaking too fast"
    body = (
        f"Current speed: {current_wpm} WPM. "
        f"Average: {average_wpm} WPM. Aim for {IDEAL_RANGE_TEXT}."
    )
    if latest_text:
        body += f" Latest: {latest_text}"

    urgent = current_wpm > IMMEDIATE_ALERT_WPM_THRESHOLD
    if send_desktop_notification(title, body, urgent=urgent):
        return get_alert_text(current_wpm)

    ring_terminal_bell()
    return f"{get_alert_text(current_wpm)} (desktop notifications unavailable)"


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
            blocksize=BLOCKSIZE,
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


def load_model(model_arch: ModelArch) -> tuple[str, ModelArch]:
    try:
        return get_model_for_language("en", model_arch)
    except Exception as exc:
        raise RuntimeError(f"Model load failed: {exc}") from exc


def transcribe_audio_streaming(
    audio: np.ndarray, model_path: str, model_arch: ModelArch
) -> str:
    if audio.size == 0:
        return ""

    try:
        with Transcriber(model_path=model_path, model_arch=model_arch) as transcriber:
            stream = transcriber.create_stream(update_interval=9999)
            try:
                stream.start()
                stream.add_audio(audio.tolist(), SAMPLE_RATE)
                transcript = stream.stop()
            finally:
                stream.close()
    except Exception as exc:
        raise RuntimeError(f"Transcription failed: {exc}") from exc

    lines = [
        normalize_transcript(line.text)
        for line in transcript.lines
        if line.text.strip()
    ]
    return " ".join(lines)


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


class LiveStatsListener(TranscriptEventListener):
    def __init__(
        self, completed_lines: deque, completed_ids: set[int], lock: threading.Lock
    ):
        self.completed_lines = completed_lines
        self.completed_ids = completed_ids
        self.lock = lock

    def on_line_completed(self, event) -> None:
        text = normalize_transcript(event.line.text)
        if not text:
            return

        with self.lock:
            if event.line.line_id in self.completed_ids:
                return
            self.completed_ids.add(event.line.line_id)
            self.completed_lines.append(
                {
                    "line_id": event.line.line_id,
                    "end_time": event.line.start_time + event.line.duration,
                    "text": text,
                    "word_count": count_words(text),
                }
            )


def prune_old_lines(
    completed_lines: deque, completed_ids: set[int], cutoff_time: float
) -> None:
    while completed_lines and completed_lines[0]["end_time"] < cutoff_time:
        expired = completed_lines.popleft()
        completed_ids.discard(expired["line_id"])


def snapshot_window_stats(
    completed_lines: deque,
    completed_ids: set[int],
    current_time: float,
    window_seconds: float,
    lock: threading.Lock,
) -> tuple[int, str]:
    cutoff_time = max(0.0, current_time - window_seconds)
    with lock:
        prune_old_lines(completed_lines, completed_ids, cutoff_time)
        window_lines = [
            line for line in completed_lines if line["end_time"] >= cutoff_time
        ]

    word_count = sum(line["word_count"] for line in window_lines)
    latest_text = window_lines[-1]["text"] if window_lines else ""
    return word_count, latest_text


def print_live_report(
    elapsed_seconds: float,
    current_wpm: int,
    average_wpm: int,
    verdict: str,
    latest_text: str,
    alert_text: str = "",
) -> None:
    message = (
        f"{format_duration(elapsed_seconds)} | Current: {current_wpm} WPM | "
        f"Average: {average_wpm} WPM | Verdict: {verdict}"
    )
    if alert_text:
        message += f" | {alert_text}"
    if latest_text:
        message += f" | Latest: {latest_text}"
    print(message)


def run_live_mode(update_every: int, window_seconds: int) -> int:
    model_path, model_arch = load_model(LIVE_MODEL_ARCH)
    lock = threading.Lock()
    completed_lines: deque = deque()
    completed_ids: set[int] = set()
    rolling_wpms: deque[int] = deque(maxlen=LIVE_AVERAGE_WINDOWS)
    sample_count = 0
    stream_error: list[Exception | None] = [None]
    consecutive_fast_updates = 0
    last_alert_at = -float("inf")

    listener = LiveStatsListener(completed_lines, completed_ids, lock)

    try:
        transcriber = Transcriber(model_path=model_path, model_arch=model_arch)
        stream = transcriber.create_stream(update_interval=0.5)
        stream.add_listener(listener)
    except Exception as exc:
        print(f"Error: Failed to start live transcriber: {exc}", file=sys.stderr)
        return 1

    def audio_callback(indata: np.ndarray, frames: int, callback_time, status) -> None:
        nonlocal sample_count
        del callback_time
        if status:
            print(f"\nAudio warning: {status}", file=sys.stderr)
        if stream_error[0] is not None:
            return
        audio_chunk = indata.astype(np.float32).reshape(-1)
        try:
            stream.add_audio(audio_chunk.tolist(), SAMPLE_RATE)
            with lock:
                sample_count += frames
        except Exception as exc:
            stream_error[0] = exc

    print(
        "Listening live with Moonshine v2 medium. "
        f"Reporting every {update_every}s over the latest {window_seconds}s. "
        "Desktop notifications fire if you stay above 160 WPM, or immediately above 200 WPM. "
        "Press Ctrl+C to stop."
    )
    if not desktop_notifications_available():
        print(
            "Desktop notifications are not available on this machine. "
            "Falling back to a terminal bell. Install `notify-send` to enable pop-up alerts.",
            file=sys.stderr,
        )

    next_report = time.monotonic() + update_every
    return_code = 0

    try:
        sd.check_input_settings(
            samplerate=SAMPLE_RATE,
            channels=CHANNELS,
            dtype="float32",
        )
        stream.start()
        with sd.InputStream(
            samplerate=SAMPLE_RATE,
            channels=CHANNELS,
            dtype="float32",
            blocksize=BLOCKSIZE,
            callback=audio_callback,
        ):
            while True:
                if stream_error[0] is not None:
                    raise RuntimeError(f"Live transcription failed: {stream_error[0]}")

                now = time.monotonic()
                if now >= next_report:
                    with lock:
                        elapsed_seconds = sample_count / SAMPLE_RATE

                    active_window = (
                        min(window_seconds, elapsed_seconds) if elapsed_seconds else 0.0
                    )
                    word_count, latest_text = snapshot_window_stats(
                        completed_lines,
                        completed_ids,
                        elapsed_seconds,
                        window_seconds,
                        lock,
                    )
                    current_wpm = calculate_wpm(word_count, active_window)
                    if current_wpm > TOO_FAST_WPM_THRESHOLD:
                        consecutive_fast_updates += 1
                    else:
                        consecutive_fast_updates = 0

                    rolling_wpms.append(current_wpm)
                    average_wpm = (
                        round(sum(rolling_wpms) / len(rolling_wpms))
                        if rolling_wpms
                        else 0
                    )

                    if should_ring_speed_alert(
                        current_wpm,
                        consecutive_fast_updates,
                        elapsed_seconds,
                        last_alert_at,
                    ):
                        alert_text = send_speed_alert(
                            current_wpm,
                            average_wpm if rolling_wpms else current_wpm,
                            latest_text,
                        )
                        last_alert_at = elapsed_seconds
                    else:
                        alert_text = get_alert_text(current_wpm)
                    print_live_report(
                        elapsed_seconds,
                        current_wpm,
                        average_wpm,
                        get_verdict(current_wpm),
                        latest_text,
                        alert_text,
                    )
                    next_report += update_every

                time.sleep(0.1)
    except KeyboardInterrupt:
        print("\nStopping live session...")
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return_code = 1
    else:
        return_code = 0
    finally:
        try:
            final_transcript = stream.stop()
            if final_transcript is not None:
                for line in final_transcript.lines:
                    text = normalize_transcript(line.text)
                    if not text:
                        continue
                    with lock:
                        if line.line_id in completed_ids:
                            continue
                        completed_ids.add(line.line_id)
                        completed_lines.append(
                            {
                                "line_id": line.line_id,
                                "end_time": line.start_time + line.duration,
                                "text": text,
                                "word_count": count_words(text),
                            }
                        )
        except Exception:
            pass
        stream.close()
        transcriber.close()

    with lock:
        elapsed_seconds = sample_count / SAMPLE_RATE

    active_window = min(window_seconds, elapsed_seconds) if elapsed_seconds else 0.0
    word_count, latest_text = snapshot_window_stats(
        completed_lines,
        completed_ids,
        elapsed_seconds,
        window_seconds,
        lock,
    )
    current_wpm = calculate_wpm(word_count, active_window)
    rolling_wpms.append(current_wpm)
    average_wpm = round(sum(rolling_wpms) / len(rolling_wpms)) if rolling_wpms else 0
    print_live_report(
        elapsed_seconds,
        current_wpm,
        average_wpm,
        get_verdict(current_wpm),
        latest_text,
        get_alert_text(current_wpm),
    )
    return return_code


def run_once_mode(duration_seconds: int) -> int:
    model_path, model_arch = load_model(LIVE_MODEL_ARCH)

    try:
        audio = record_audio(duration_seconds)
        print("\nTranscribing...\n")
        transcript = transcribe_audio_streaming(audio, model_path, model_arch)
    except RuntimeError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    transcript = normalize_transcript(transcript)
    actual_duration_seconds = get_duration_seconds(audio)
    word_count = count_words(transcript)
    wpm = calculate_wpm(word_count, actual_duration_seconds)
    print_results(transcript, word_count, actual_duration_seconds, wpm)
    return 0


def main() -> int:
    args = parse_args()
    if args.once:
        return run_once_mode(args.time)
    return run_live_mode(args.update_every, args.window)


if __name__ == "__main__":
    raise SystemExit(main())
