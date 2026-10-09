from __future__ import annotations

import time
from pathlib import Path

import pygame  # type: ignore[import-not-found]


PROJECT_ROOT = Path(__file__).resolve().parents[1]
TRACKS_ROOT = PROJECT_ROOT / "Sounds" / "tracks"
SUPPORTED_AUDIO_EXTENSIONS = {".ogg", ".wav", ".mp3"}

_bpm = 120.0
_beat_started_at: float | None = None
_pending_sounds: list[tuple[float, str, pygame.mixer.Sound, bool]] = []
_active_channels: dict[str, pygame.mixer.Channel] = {}


def _ensure_mixer() -> None:
    if not pygame.mixer.get_init():
        pygame.mixer.init()


def set_bpm(bpm: float) -> None:
    """Set the shared tempo used to quantize new sounds to the next beat."""
    global _bpm, _beat_started_at
    if bpm <= 0:
        raise ValueError("bpm must be greater than zero")
    _bpm = bpm
    _beat_started_at = time.monotonic()


def _next_beat_at(now: float) -> float:
    global _beat_started_at
    if _beat_started_at is None:
        _beat_started_at = now

    beat_duration = 60.0 / _bpm
    elapsed_beats = (now - _beat_started_at) / beat_duration
    next_beat = int(elapsed_beats) + 1
    return _beat_started_at + next_beat * beat_duration


def _track_for_finger(finger: str) -> Path:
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
            f"Add an .ogg, .wav, or .mp3 file."
        )
    return tracks[0]


def play_finger_sound(finger: str, *, bpm: float | None = None) -> None:
    """Queue a finger track to start on the next beat of the shared clock."""
    if bpm is not None:
        set_bpm(bpm)
    _ensure_mixer()
    track_path = _track_for_finger(finger)
    sound = pygame.mixer.Sound(str(track_path))
    _pending_sounds.append((_next_beat_at(time.monotonic()), finger, sound, True))


def update() -> None:
    """Start queued sounds whose beat boundary has been reached."""
    _ensure_mixer()
    now = time.monotonic()
    ready = [item for item in _pending_sounds if item[0] <= now]
    _pending_sounds[:] = [item for item in _pending_sounds if item[0] > now]

    for _, finger, sound, loops_forever in ready:
        channel = pygame.mixer.find_channel()
        if channel is None:
            raise RuntimeError("No free mixer channel is available")
        previous_channel = _active_channels.get(finger)
        if previous_channel is not None:
            previous_channel.stop()
        channel.play(sound, loops=-1 if loops_forever else 0)
        _active_channels[finger] = channel


def stop_finger_sound(finger: str) -> None:
    """Stop the currently playing track assigned to a finger."""
    _pending_sounds[:] = [
        item for item in _pending_sounds if item[1] != finger
    ]
    channel = _active_channels.pop(finger, None)
    if channel is not None:
        channel.stop()


def toggle_finger_sound(finger: str, *, bpm: float | None = None) -> bool:
    """Start a finger track, or stop it if it is already queued or playing."""
    is_queued = any(item[1] == finger for item in _pending_sounds)
    channel = _active_channels.get(finger)
    if is_queued or (channel is not None and channel.get_busy()):
        stop_finger_sound(finger)
        return False

    play_finger_sound(finger, bpm=bpm)
    return True


def start_loop(sound_file: str) -> None:
    """Start the legacy single music loop API."""
    _ensure_mixer()
    pygame.mixer.music.load(sound_file)
    pygame.mixer.music.play(-1)


def stop_loop() -> None:
    pygame.mixer.music.stop()


def stop_all() -> None:
    """Stop queued and currently playing finger tracks."""
    _pending_sounds.clear()
    _active_channels.clear()
    if pygame.mixer.get_init():
        pygame.mixer.stop()
