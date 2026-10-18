from __future__ import annotations

import threading
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import sounddevice as sd
from pedalboard import (
    Chorus,
    Delay,
    HighpassFilter,
    LowpassFilter,
    Pedalboard,
)
from pedalboard.io import AudioFile


PROJECT_ROOT = Path(__file__).resolve().parents[1]
TRACKS_ROOT = PROJECT_ROOT / "Sounds" / "tracks"
SUPPORTED_AUDIO_EXTENSIONS = {".ogg", ".wav", ".mp3"}
BEATS_PER_BAR = 4
OUTPUT_SAMPLE_RATE = 44100
BLOCK_SIZE = 1024

_bpm = 150.0
_beat_started_at: float | None = None
_state_lock = threading.RLock()
_stream: sd.OutputStream | None = None
_pending_sounds: list[tuple[float, str, np.ndarray]] = []
_active_tracks: dict[str, "_ActiveTrack"] = {}
_echo_amount = 0.0
_flanger_amount = 0.0
_filter_open = 0.5
_filter_enabled = False
FILTER_MIN_HZ = 200.0
FILTER_MAX_HZ = 18000.0


@dataclass
class _ActiveTrack:
    # Audio and playback state for one looping finger track.

    # Audio is stored as [channels, samples], and position marks the next sample to read when 
    # the callback asks for another output block.
    audio: np.ndarray
    position: int
    effects: Pedalboard


def _next_bar_at(now: float) -> float:
    # Return the next bar boundary after `now`.
    global _beat_started_at
    if _beat_started_at is None:
        _beat_started_at = now

    beat_duration = 60.0 / _bpm
    elapsed_beats = (now - _beat_started_at) / beat_duration
    next_bar = int(elapsed_beats / BEATS_PER_BAR) + 1
    return _beat_started_at + next_bar * BEATS_PER_BAR * beat_duration


def _track_for_finger(finger: str) -> Path:
    # Find the first supported audio file assigned to a finger.
    track_directory = TRACKS_ROOT / finger
    if not track_directory.is_dir():
        raise FileNotFoundError(
            f"No track directory found for '{finger}': {track_directory}"
        )

    tracks = sorted(
        path
        for path in track_directory.rglob("*")
        if path.is_file() and path.suffix.lower() in SUPPORTED_AUDIO_EXTENSIONS
    )
    if not tracks:
        raise FileNotFoundError(
            f"No audio track found in {track_directory}. "
            "Add an .ogg, .wav, or .mp3 file."
        )
    return tracks[0]


def _load_track(path: Path) -> np.ndarray:
    # Load a track and normalize it to stereo float32 audio.
    with AudioFile(str(path)) as audio_file:
        if audio_file.samplerate != OUTPUT_SAMPLE_RATE:
            raise ValueError(
                f"{path.name} uses {audio_file.samplerate} Hz; "
                f"tracks must use {OUTPUT_SAMPLE_RATE} Hz."
            )
        audio = audio_file.read(audio_file.frames).astype(np.float32)

    if audio.ndim == 1:
        # Duplicate mono audio into left and right channels.
        audio = np.vstack((audio, audio))
    elif audio.shape[0] == 1:
        # Some files report one channel with an explicit channel dimension.
        audio = np.repeat(audio, 2, axis=0)
    elif audio.shape[0] > 2:
        # The mixer always outputs stereo, so ignore channels beyond the first two.
        audio = audio[:2]
    return audio


def _make_effects() -> Pedalboard:
    # Create one independent effect chain for a playing track.
    return Pedalboard(
        [
            Delay(
                delay_seconds=0.18,
                feedback=0.0,
                mix=0.0,
            ),
            Chorus(
                rate_hz=0.35,
                depth=0.0,
                centre_delay_ms=2.0,
                feedback=0.0,
                mix=0.0,
            ),
            LowpassFilter(cutoff_frequency_hz=1000.0),
            HighpassFilter(cutoff_frequency_hz=20.0),
        ]
    )


def _apply_controls(effects: Pedalboard) -> None:
    # Translate gesture amounts into pedalboard parameters.
    # Gesture values arrive normalized from 0.0 to 1.0 and are scaled hereso the hand controller cannot push an effect beyond its safe range.
    echo = effects[0]
    flanger = effects[1]
    lowpass = effects[2]
    echo.feedback = 0.65 * _echo_amount
    echo.mix = 0.8 * _echo_amount
    flanger.depth = 0.85 * _flanger_amount
    flanger.feedback = 0.5 * _flanger_amount
    flanger.mix = 0.8 * _flanger_amount
    if _filter_enabled:
        lowpass.cutoff_frequency_hz = (
            FILTER_MIN_HZ
            * (FILTER_MAX_HZ / FILTER_MIN_HZ) ** _filter_open
        )
    else:
        lowpass.cutoff_frequency_hz = FILTER_MAX_HZ


def _audio_callback(
    outdata: np.ndarray,
    frames: int,
    _time_info: object,
    _status: object,
) -> None:
    # Mix scheduled tracks into the next sounddevice output block.
    outdata.fill(0)
    block_started = time.monotonic()
    block_ended = block_started + frames / OUTPUT_SAMPLE_RATE

    with _state_lock:
        # The callback runs on the audio thread, while the camera thread can
        # queue or stop tracks. The lock keeps those shared lists consistent.
        # Split the block at every scheduled start so a new track begins at
        # the correct sample instead of waiting for the next audio callback.
        ready = [
            item for item in _pending_sounds
            if item[0] <= block_ended
        ]
        _pending_sounds[:] = [
            item for item in _pending_sounds
            if item[0] > block_ended
        ]

        boundaries = [0]
        scheduled: list[tuple[int, str, np.ndarray]] = []
        for start_at, finger, audio in ready:
            offset = max(
                0,
                min(
                    frames,
                    round((start_at - block_started) * OUTPUT_SAMPLE_RATE),
                ),
            )
            boundaries.append(offset)
            scheduled.append((offset, finger, audio))
        boundaries.append(frames)

        for segment_start, segment_end in zip(
            sorted(set(boundaries)),
            sorted(set(boundaries))[1:],
        ):
            for offset, finger, audio in scheduled:
                if offset <= segment_start:
                    _active_tracks[finger] = _ActiveTrack(
                        audio=audio,
                        position=0,
                        effects=_make_effects(),
                    )

            segment_frames = segment_end - segment_start
            if segment_frames <= 0:
                continue
            mixed = np.zeros((2, segment_frames), dtype=np.float32)

            for track in _active_tracks.values():
                _apply_controls(track.effects)
                remaining = segment_frames
                destination = 0
                while remaining:
                    available = min(
                        remaining,
                        track.audio.shape[1] - track.position,
                    )
                    chunk = track.audio[
                        :,
                        track.position:track.position + available,
                    ]
                    mixed[:, destination:destination + available] += (
                        track.effects.process(
                            chunk,
                            OUTPUT_SAMPLE_RATE,
                        )
                    )
                    # Wrapping the position makes each track loop forever.
                    track.position = (
                        track.position + available
                    ) % track.audio.shape[1]
                    destination += available
                    remaining -= available

            outdata[segment_start:segment_end] = np.clip(
                mixed.T,
                -1.0,
                1.0,
            )


def _ensure_audio_stream() -> None:
    # Start the shared output stream once, on demand.
    global _stream
    with _state_lock:
        if _stream is None:
            _stream = sd.OutputStream(
                samplerate=OUTPUT_SAMPLE_RATE,
                blocksize=BLOCK_SIZE,
                channels=2,
                dtype="float32",
                callback=_audio_callback,
            )
            _stream.start()


def set_bpm(bpm: float) -> None:
    # Set the shared tempo used to quantize new sounds to the next bar.
    global _bpm, _beat_started_at
    if bpm <= 0:
        raise ValueError("bpm must be greater than zero")
    with _state_lock:
        _bpm = bpm
        _beat_started_at = time.monotonic()


def set_effect_controls(
    *,
    echo_up: float,
    flanger_down: float,
    filter_right: float,
    filter_left: float,
) -> None:
    # Apply pinch directions to effects; zero horizontal control bypasses LPF (low-pass filter).
    # Clamping also makes this function safe if a caller supplies a value
    # slightly outside the normalized gesture range.
    global _echo_amount, _flanger_amount, _filter_open, _filter_enabled
    with _state_lock:
        _echo_amount = max(0.0, min(1.0, echo_up))
        _flanger_amount = max(0.0, min(1.0, flanger_down))
        right = max(0.0, min(1.0, filter_right))
        left = max(0.0, min(1.0, filter_left))
        _filter_enabled = not (right == 0.0 and left == 0.0)
        _filter_open = max(0.0, min(1.0, 0.5 + 0.5 * (right - left)))


def play_finger_sound(finger: str, *, bpm: float | None = None) -> None:
    # Queue a finger track to start on the next synchronized bar.
    if bpm is not None:
        set_bpm(bpm)
    _ensure_audio_stream()
    audio = _load_track(_track_for_finger(finger))
    with _state_lock:
        _pending_sounds.append(
            (_next_bar_at(time.monotonic()), finger, audio)
        )
        _pending_sounds.sort(key=lambda item: item[0])


def update() -> None:
    # Keep the audio stream initialized.
    _ensure_audio_stream()


def stop_finger_sound(finger: str) -> None:
    # Remove queued and currently playing audio for one finger.
    with _state_lock:
        _pending_sounds[:] = [
            item for item in _pending_sounds if item[1] != finger
        ]
        _active_tracks.pop(finger, None)

def toggle_finger_sound(finger: str, *, bpm: float | None = None) -> bool:
    # Start a finger loop, or stop it when it is already queued/playing.
    with _state_lock:
        is_queued = any(item[1] == finger for item in _pending_sounds)
        is_active = finger in _active_tracks
    if is_queued or is_active:
        stop_finger_sound(finger)
        return False

    play_finger_sound(finger, bpm=bpm)
    return True


def stop_all() -> None:
    # Clear every queued and active track without closing the stream.
    with _state_lock:
        _pending_sounds.clear()
        _active_tracks.clear()


def close() -> None:
    # Stop playback and release the shared audio device.
    global _stream
    with _state_lock:
        stop_all()
        if _stream is not None:
            _stream.stop()
            _stream.close()
            _stream = None
