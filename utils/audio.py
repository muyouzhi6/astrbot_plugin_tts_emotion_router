import array
import asyncio
from dataclasses import dataclass
import logging
import math
from pathlib import Path
import shutil
import statistics
import sys
import time
from typing import Optional
import wave

from ..core.constants import (
    AUDIO_CLEANUP_TTL_SECONDS,
    AUDIO_MIN_VALID_SIZE,
    AUDIO_VALID_EXTENSIONS,
)

logger = logging.getLogger(__name__)

TAIL_FRAME_MS = 5.0
TAIL_THRESHOLD_RATIO = 0.1
TAIL_MIN_DURATION_MS = 300.0
TAIL_MIN_LAST_SYLLABLE_MS = 120.0
TAIL_LOW_PEAK_RATIO = 0.7
TAIL_MIN_SILENCE_MS = 10.0


@dataclass(frozen=True)
class WavTailAnalysis:
    """Acoustic summary of the final syllable in a WAV file."""

    checked: bool
    ok: bool
    reason: str = ""
    duration_ms: float = 0.0
    last_syllable_ms: float = 0.0
    last_syllable_peak: float = 0.0
    median_peak: float = 0.0
    tail_silence_ms: float = 0.0


def ensure_dir(p: Path):
    """
    同步确保目录存在（非阻塞不严重，可保持同步或在初始化调用）。
    如果需要在运行时频繁调用，建议改用 async_ensure_dir。
    """
    p.mkdir(parents=True, exist_ok=True)
    import tempfile
    with tempfile.TemporaryFile(dir=p):
        pass


async def async_ensure_dir(p: Path):
    """异步确保目录存在。"""
    await asyncio.to_thread(ensure_dir, p)


async def cleanup_dir(root: Path, ttl_seconds: int = AUDIO_CLEANUP_TTL_SECONDS):
    """异步清理目录。"""

    def _cleanup():
        try:
            if not root.exists():
                return
            now = time.time()
            for f in root.glob("**/*"):
                try:
                    if not any(part.startswith('.') for part in f.relative_to(root).parts) and f.is_file() and (now - f.stat().st_mtime) > ttl_seconds:
                        f.unlink()
                except Exception:
                    pass
        except Exception:
            pass

    await asyncio.to_thread(_cleanup)


async def append_audio_silence(
    audio_path: Path,
    output_path: Path,
    duration_ms: int,
    *,
    audio_format: str,
    sample_rate: Optional[int] = None,
) -> Path:
    """Append silence without exposing a partially written output file.

    Args:
        audio_path: Source audio path.
        output_path: Destination path for the padded audio.
        duration_ms: Silence duration in milliseconds.
        audio_format: Source and destination audio format.
        sample_rate: PCM sample rate when the format is raw PCM.

    Returns:
        The destination path.

    Raises:
        RuntimeError: If the audio cannot be padded.
        ValueError: If the format or PCM sample rate is invalid.
    """
    if duration_ms <= 0:
        await asyncio.to_thread(shutil.copyfile, audio_path, output_path)
        return output_path

    fmt = str(audio_format or "").strip().lower()
    output_path.parent.mkdir(parents=True, exist_ok=True)

    if fmt == "wav":

        def _append_pcm_wav() -> None:
            with wave.open(str(audio_path), "rb") as source:
                params = source.getparams()
                if params.comptype != "NONE":
                    raise wave.Error(f"unsupported WAV compression: {params.comptype}")
                frames = source.readframes(params.nframes)

            silence_frames = round(params.framerate * duration_ms / 1000)
            silence_byte = b"\x80" if params.sampwidth == 1 else b"\x00"
            silence = silence_byte * silence_frames * params.nchannels * params.sampwidth
            with wave.open(str(output_path), "wb") as target:
                target.setparams(params)
                target.writeframes(frames)
                target.writeframes(silence)

        try:
            await asyncio.to_thread(_append_pcm_wav)
            return output_path
        except (EOFError, OSError, wave.Error) as exc:
            logger.warning(
                "append_audio_silence: native WAV padding failed, falling back to ffmpeg: %s",
                exc,
            )

    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise RuntimeError("ffmpeg is required to append silence to this audio format")

    args = [ffmpeg, "-hide_banner", "-loglevel", "error", "-y"]
    if fmt == "pcm":
        if not sample_rate or sample_rate <= 0:
            raise ValueError("sample_rate is required for raw PCM padding")
        args.extend(["-f", "s16le", "-ar", str(sample_rate), "-ac", "1"])

    args.extend(
        [
            "-i",
            str(audio_path),
            "-af",
            f"apad=pad_dur={duration_ms / 1000:.3f}",
        ]
    )
    if fmt == "wav":
        args.extend(["-c:a", "pcm_s16le"])
    elif fmt == "mp3":
        args.extend(["-c:a", "libmp3lame"])
    elif fmt == "opus":
        args.extend(["-c:a", "libopus"])
    elif fmt == "pcm":
        args.extend(["-c:a", "pcm_s16le", "-f", "s16le"])
    else:
        raise ValueError(f"unsupported audio format for silence padding: {fmt}")
    args.append(str(output_path))

    process = await asyncio.create_subprocess_exec(
        *args,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    _, stderr = await process.communicate()
    if process.returncode != 0:
        output_path.unlink(missing_ok=True)
        detail = stderr.decode("utf-8", errors="replace").strip()
        raise RuntimeError(f"ffmpeg silence padding failed: {detail}")

    return output_path


async def validate_audio_file(
    audio_path: Path,
    expected_format: Optional[str] = None,
    *,
    strict_format: bool = False,
) -> bool:
    """Validate an audio file asynchronously.

    Args:
        audio_path: Audio file path.
        expected_format: Expected format such as mp3, wav, opus, or pcm.
        strict_format: Return false when the file header does not match.

    Returns:
        Whether the file passed validation.
    """
    return await asyncio.to_thread(
        _validate_audio_file_sync,
        audio_path,
        expected_format,
        strict_format,
    )


def _validate_audio_file_sync(
    audio_path: Path,
    expected_format: Optional[str] = None,
    strict_format: bool = False,
) -> bool:
    """验证音频文件是否有效（同步实现）。"""
    try:
        if not audio_path.exists():
            logger.error(f"validate_audio_file: file not found: {audio_path}")
            return False

        file_size = audio_path.stat().st_size
        if file_size == 0:
            logger.error(f"validate_audio_file: file is empty: {audio_path}")
            return False

        if file_size < AUDIO_MIN_VALID_SIZE:
            logger.error(
                f"validate_audio_file: file too small ({file_size} bytes): {audio_path}"
            )
            return False

        # 扩展名检查
        if (
            audio_path.suffix.lower()
            and audio_path.suffix.lower() not in AUDIO_VALID_EXTENSIONS
        ):
            logger.warning(f"validate_audio_file: unexpected extension: {audio_path}")

        # 文件头检查
        if expected_format:
            try:
                with open(audio_path, "rb") as f:
                    header = f.read(12)

                fmt = expected_format.lower()
                header_valid = True
                if fmt == "mp3":
                    # MP3: ID3 or sync word
                    header_valid = bool(
                        header.startswith(b"ID3")
                        or header.startswith(b"\xff\xfb")
                        or header.startswith(b"\xff\xfa")
                        or (
                            len(header) >= 2
                            and header[0] == 0xFF
                            and (header[1] & 0xE0) == 0xE0
                        )
                    )
                elif fmt == "wav":
                    # WAV: RIFF ... WAVE
                    header_valid = header.startswith(b"RIFF") and b"WAVE" in header
                elif fmt == "opus":
                    # Opus: OggS
                    header_valid = header.startswith(b"OggS")

                if not header_valid:
                    message = (
                        f"validate_audio_file: {fmt.upper()} header check failed for "
                        f"{audio_path}"
                    )
                    if strict_format:
                        logger.error(message)
                        return False
                    logger.warning(f"{message}, but proceeding")

                if fmt == "wav" and strict_format:
                    with wave.open(str(audio_path), "rb") as wav_file:
                        if wav_file.getnframes() <= 0 or wav_file.getframerate() <= 0:
                            logger.error(
                                "validate_audio_file: WAV contains no decodable frames: %s",
                                audio_path,
                            )
                            return False
                        frames = wav_file.readframes(wav_file.getnframes())
                        if len(frames) != wav_file.getnframes() * wav_file.getnchannels() * wav_file.getsampwidth():
                            return False
            except Exception as e:
                if strict_format:
                    logger.error(f"validate_audio_file: format validation error: {e}")
                    return False
                logger.warning(f"validate_audio_file: header check error: {e}")

        logger.info(f"validate_audio_file: passed: {audio_path} ({file_size} bytes)")
        return True
    except Exception as e:
        logger.error(
            f"validate_audio_file: validation failed: {audio_path}, error: {e}"
        )
        return False


def _read_wav_mono(audio_path: Path) -> tuple[list[float], int]:
    with wave.open(str(audio_path), "rb") as wav_file:
        if wav_file.getcomptype() != "NONE":
            raise ValueError(f"unsupported WAV compression: {wav_file.getcomptype()}")
        channels = wav_file.getnchannels()
        width = wav_file.getsampwidth()
        rate = wav_file.getframerate()
        frames = wav_file.readframes(wav_file.getnframes())
    if channels <= 0 or rate <= 0:
        raise ValueError("invalid WAV parameters")
    if width == 1:
        values = [(byte - 128) / 128.0 for byte in frames]
    elif width == 2:
        raw = array.array("h")
        raw.frombytes(frames)
        if sys.byteorder == "big":
            raw.byteswap()
        values = [value / 32768.0 for value in raw]
    elif width == 3:
        values = []
        for offset in range(0, len(frames) - 2, 3):
            value = int.from_bytes(frames[offset:offset + 3], "little", signed=True)
            values.append(value / 8388608.0)
    elif width == 4:
        raw = array.array("i")
        raw.frombytes(frames)
        if sys.byteorder == "big":
            raw.byteswap()
        values = [value / 2147483648.0 for value in raw]
    else:
        raise ValueError(f"unsupported WAV sample width: {width}")
    if channels > 1:
        mono = []
        for offset in range(0, len(values) - channels + 1, channels):
            mono.append(sum(values[offset:offset + channels]) / channels)
        values = mono
    return values, rate


def _frame_levels(samples: list[float], frame_len: int) -> list[float]:
    levels = []
    for start in range(0, len(samples), frame_len):
        chunk = samples[start:start + frame_len]
        if not chunk:
            break
        levels.append(math.sqrt(sum(value * value for value in chunk) / len(chunk)))
    return levels


def analyze_wav_tail(
    audio_path: Path,
    *,
    frame_ms: float = TAIL_FRAME_MS,
    threshold_ratio: float = TAIL_THRESHOLD_RATIO,
    min_duration_ms: float = TAIL_MIN_DURATION_MS,
    min_last_syllable_ms: float = TAIL_MIN_LAST_SYLLABLE_MS,
    low_peak_ratio: float = TAIL_LOW_PEAK_RATIO,
    min_tail_silence_ms: float = TAIL_MIN_SILENCE_MS,
) -> WavTailAnalysis:
    """Check whether a WAV file ends with a shortened or hard-cut syllable.

    Uses a 5 ms RMS envelope and a threshold at 10% of the global peak.
    Returns ``checked=False`` when the file is too short, silent, or not
    readable as PCM WAV, so callers can treat it as "no verdict".
    """
    try:
        samples, rate = _read_wav_mono(audio_path)
    except (EOFError, OSError, ValueError, wave.Error) as exc:
        logger.warning("analyze_wav_tail: cannot read %s: %s", audio_path, exc)
        return WavTailAnalysis(checked=False, ok=True, reason="unreadable")
    if not samples or rate <= 0:
        return WavTailAnalysis(checked=False, ok=True, reason="empty")
    duration_ms = len(samples) * 1000.0 / rate
    if duration_ms < min_duration_ms:
        return WavTailAnalysis(
            checked=False, ok=True, reason="too_short", duration_ms=duration_ms
        )
    frame_len = max(1, round(rate * frame_ms / 1000.0))
    levels = _frame_levels(samples, frame_len)
    global_peak = max(levels)
    if global_peak <= 1e-6:
        return WavTailAnalysis(
            checked=False, ok=True, reason="silent", duration_ms=duration_ms
        )
    threshold = global_peak * threshold_ratio
    active = [level >= threshold for level in levels]
    runs = []
    start = None
    for index, is_active in enumerate(active):
        if is_active and start is None:
            start = index
        elif not is_active and start is not None:
            runs.append((start, index))
            start = None
    if start is not None:
        runs.append((start, len(active)))
    if not runs:
        return WavTailAnalysis(
            checked=False, ok=True, reason="no_active", duration_ms=duration_ms
        )
    trailing = 0
    for is_active in reversed(active):
        if is_active:
            break
        trailing += 1
    tail_silence_ms = trailing * frame_ms
    last_start, last_end = runs[-1]
    last_syllable_ms = (last_end - last_start) * frame_ms
    last_peak = max(levels[last_start:last_end])
    median_peak = statistics.median(
        max(levels[start:end]) for start, end in runs
    )
    reason = ""
    if tail_silence_ms <= min_tail_silence_ms:
        reason = "hard_cut"
    elif (
        len(runs) >= 3
        and last_syllable_ms < min_last_syllable_ms
        and last_peak < median_peak * low_peak_ratio
    ):
        reason = "short_tail"
    return WavTailAnalysis(
        checked=True,
        ok=not reason,
        reason=reason,
        duration_ms=duration_ms,
        last_syllable_ms=last_syllable_ms,
        last_syllable_peak=last_peak,
        median_peak=median_peak,
        tail_silence_ms=tail_silence_ms,
    )
