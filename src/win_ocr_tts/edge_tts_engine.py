"""Microsoft Edge online Neural TTS engine with low-latency streaming and WinRT playback.

Adapted from py-edge-tts-flash:
- Splits long passages (including 1000+ chars) into sentence/clause chunks with a short
  opening chunk so speech begins in ~0.3-0.6s.
- Concurrently prefetches upcoming chunks (PREFETCH_CONCURRENCY = 3) over a shared
  aiohttp TCPConnector while earlier chunks play via Windows 11 native WinRT MediaPlayer.
- Caches synthesized MP3 chunks in memory for instant replay and fast MP3 export.
- Provides online Edge voice catalog discovery, filtering, and localized preview samples.
"""

from __future__ import annotations

import asyncio
import os
import re
import threading
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from .config import DEFAULT_EDGE_VOICE_ID, TtsSettings
from .tts import import_winrt_playback

# Keep the first chunk short so speech starts in ~0.3-0.6s even on 1000+ char articles,
# then use larger sentence-aligned chunks for smooth, natural prosody.
FIRST_CHUNK_MAX_CHARS = 40
NEXT_CHUNK_MAX_CHARS = 120
PREFETCH_CONCURRENCY = 2
READY_QUEUE_MAXSIZE = 6
SYNTH_MAX_RETRIES = 2

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[。！？!?；;…])\s*")
_CLAUSE_SPLIT_RE = re.compile(r"(?<=[，、,：:])\s*")
_SPEAKABLE_RE = re.compile(r"[\w\u4e00-\u9fff]")

# 2 Taiwan Traditional Chinese, 2 Mainland Mandarin, 2 US English built-in defaults
DEFAULT_EDGE_VOICES: list[tuple[str, str]] = [
    ("Microsoft 曉臻 Online (Natural) - Chinese (Taiwan)", "zh-TW-HsiaoChenNeural"),
    ("Microsoft 雲哲 Online (Natural) - Chinese (Taiwan)", "zh-TW-YunJheNeural"),
    ("Microsoft 晓晓 Online (Natural) - Chinese (Mainland)", "zh-CN-XiaoxiaoNeural"),
    ("Microsoft 云希 Online (Natural) - Chinese (Mainland)", "zh-CN-YunxiNeural"),
    ("Microsoft Jenny Online (Natural) - English (United States)", "en-US-JennyNeural"),
    ("Microsoft Guy Online (Natural) - English (United States)", "en-US-GuyNeural"),
]

_LOCALE_SAMPLES: dict[str, str] = {
    "zh-TW": "你好，這是一段語音試聽範例，歡迎使用語音朗讀工具。",
    "zh-HK": "你好，呢段係語音試聽示範，歡迎使用語音朗讀工具。",
    "zh": "你好！这是一段语音试听示例，欢迎使用微软神经语音朗读工具。",
    "en": "Hello! This is a quick voice preview sample for the TTS reader.",
    "ja": "こんにちは。これは音声プレビューのサンプルです。",
    "ko": "안녕하세요. 음성 미리듣기 샘플입니다.",
    "fr": "Bonjour ! Ceci est un aperçu vocal pour tester cette voix.",
    "de": "Hallo! Dies ist eine kurze Sprachvorschau zum Testen dieser Stimme.",
    "es": "¡Hola! Esta es una breve muestra de voz para probar la lectura.",
}


@dataclass(frozen=True)
class EdgeVoiceEntry:
    """A configured Microsoft Edge neural voice shown in the voice dropdown."""

    label: str
    id: str
    source: Literal["default", "custom"] = "default"


def _import_edge_tts() -> Any:
    """Lazily import edge_tts so offline WinRT workflows work without it."""
    try:
        import edge_tts
    except ImportError as exc:
        raise RuntimeError(
            "找不到 edge-tts 套件，請先執行 `pip install -e .` 安裝依賴。"
        ) from exc
    return edge_tts


def _import_aiohttp() -> Any:
    try:
        import aiohttp
    except ImportError as exc:
        raise RuntimeError(
            "找不到 aiohttp 套件，請先執行 `pip install -e .` 安裝依賴。"
        ) from exc
    return aiohttp


def format_edge_rate(rate: float) -> str:
    """Convert a multiplier (0.5..3.0, 1.0=normal) into edge-tts percentage syntax.

    Microsoft Edge Neural TTS reliably supports -50% (0.5x) to +100% (2.0x).
    """
    clamped = max(0.5, min(2.0, float(rate)))
    pct = int(round((clamped - 1.0) * 100))
    return f"{pct:+d}%"


def format_edge_pitch(pitch: float) -> str:
    """Convert a pitch multiplier (0.5..2.0, 1.0=normal) into edge-tts Hz syntax.

    Maps 0.50 -> -25Hz, 1.00 -> +0Hz, 2.00 -> +50Hz.
    """
    clamped = max(0.5, min(2.0, float(pitch)))
    hz = int(round((clamped - 1.0) * 50))
    return f"{hz:+d}Hz"


def merge_edge_voices(custom_voices: list[dict[str, str]] | None = None) -> list[EdgeVoiceEntry]:
    """Merge built-in default Edge voices with user-added custom voices.

    Deduplicates by voice ID and disambiguates colliding labels.
    """
    entries: list[EdgeVoiceEntry] = [
        EdgeVoiceEntry(label=label, id=vid, source="default")
        for label, vid in DEFAULT_EDGE_VOICES
    ]

    for item in custom_voices or []:
        if not isinstance(item, dict):
            continue
        label = str(item.get("label", "")).strip()
        vid = str(item.get("id", "")).strip()
        if label and vid:
            entries.append(EdgeVoiceEntry(label=label, id=vid, source="custom"))

    seen_ids: set[str] = set()
    unique: list[EdgeVoiceEntry] = []
    for entry in entries:
        if entry.id not in seen_ids:
            seen_ids.add(entry.id)
            unique.append(entry)

    label_counts: dict[str, int] = {}
    for entry in unique:
        label_counts[entry.label] = label_counts.get(entry.label, 0) + 1

    result: list[EdgeVoiceEntry] = []
    for entry in unique:
        if label_counts[entry.label] > 1:
            result.append(
                EdgeVoiceEntry(
                    label=f"{entry.label} ({entry.id})",
                    id=entry.id,
                    source=entry.source,
                )
            )
        else:
            result.append(entry)
    return result


async def fetch_edge_voice_catalog_async(
    edge_tts_module: Any | None = None,
) -> list[dict[str, str]]:
    """Fetch all non-deprecated Microsoft Edge Neural voices via edge-tts."""
    mod = edge_tts_module or _import_edge_tts()
    raw_voices: list[Any] = await mod.list_voices()
    catalog: list[dict[str, str]] = []
    for v in raw_voices:
        if v.get("Status") == "Deprecated":
            continue
        short_name = str(v.get("ShortName", "")).strip()
        friendly_name = str(v.get("FriendlyName", "") or short_name).strip()
        locale = str(v.get("Locale", "")).strip()
        gender = str(v.get("Gender", "")).strip()
        if not short_name:
            continue
        catalog.append(
            {
                "label": friendly_name,
                "id": short_name,
                "locale": locale,
                "gender": gender,
            }
        )
    catalog.sort(key=lambda item: (item["locale"].lower(), item["label"].lower()))
    return catalog


def filter_edge_catalog(
    catalog: list[dict[str, str]],
    query: str = "",
    locale: str = "All",
) -> list[dict[str, str]]:
    """Filter fetched Edge voice catalog entries by search query and locale."""
    q = query.strip().lower()
    loc = locale.strip()
    filtered: list[dict[str, str]] = []
    for item in catalog:
        if loc and loc != "All" and item.get("locale", "") != loc:
            continue
        if q:
            haystack = " ".join(
                (
                    item.get("label", ""),
                    item.get("id", ""),
                    item.get("locale", ""),
                    item.get("gender", ""),
                )
            ).lower()
            if q not in haystack:
                continue
        filtered.append(item)
    return filtered


def preview_sample_for_locale(locale: str) -> str:
    """Return a short localized sample sentence for previewing a voice."""
    if locale in _LOCALE_SAMPLES:
        return _LOCALE_SAMPLES[locale]
    prefix = locale.split("-", 1)[0].lower() if locale else ""
    if prefix in _LOCALE_SAMPLES:
        return _LOCALE_SAMPLES[prefix]
    return _LOCALE_SAMPLES["en"]


def _split_long_piece(piece: str, max_chars: int) -> list[str]:
    """Split a long sentence along clause punctuation, spaces, or hard boundaries."""
    piece = piece.strip()
    if len(piece) <= max_chars:
        return [piece] if piece else []

    clauses = [c.strip() for c in _CLAUSE_SPLIT_RE.split(piece) if c.strip()]
    results: list[str] = []
    current = ""

    for clause in clauses:
        if len(clause) > max_chars:
            if current:
                results.append(current)
                current = ""
            remaining = clause
            while len(remaining) > max_chars:
                cut = remaining.rfind(" ", max_chars // 2, max_chars + 1)
                if cut == -1:
                    cut = max_chars
                part = remaining[:cut].strip()
                if part:
                    results.append(part)
                remaining = remaining[cut:].strip()
            if remaining:
                current = remaining
        elif not current:
            current = clause
        elif len(current) + len(clause) <= max_chars:
            current = f"{current}{clause}"
        else:
            results.append(current)
            current = clause

    if current:
        results.append(current)
    return results


def split_text_for_streaming(
    text: str,
    first_max_chars: int = FIRST_CHUNK_MAX_CHARS,
    next_max_chars: int = NEXT_CHUNK_MAX_CHARS,
) -> list[str]:
    """Split text into speakable chunks with a short first chunk for fast time-to-first-audio."""
    paragraphs = [p.strip() for p in re.split(r"\n+", text.strip()) if p.strip()]
    raw_sentences: list[str] = []
    for para in paragraphs:
        for sentence in _SENTENCE_SPLIT_RE.split(para):
            sentence = sentence.strip()
            if sentence and _SPEAKABLE_RE.search(sentence):
                raw_sentences.append(sentence)

    if not raw_sentences:
        return []

    chunks: list[str] = []
    current = ""

    for sentence in raw_sentences:
        limit = first_max_chars if not chunks else next_max_chars

        # If we don't have the first chunk yet and the opening sentence is long,
        # split it early so playback begins right away.
        if not chunks and not current and len(sentence) > first_max_chars:
            parts = _split_long_piece(sentence, first_max_chars)
            if parts:
                chunks.append(parts[0])
                remainder = "".join(parts[1:]).strip()
                if remainder:
                    for sub in _split_long_piece(remainder, next_max_chars):
                        if not current:
                            current = sub
                        elif len(current) + len(sub) <= next_max_chars:
                            sep = " " if current[-1].isascii() and sub[0].isascii() else ""
                            current = f"{current}{sep}{sub}"
                        else:
                            chunks.append(current)
                            current = sub
            continue

        if len(sentence) > limit:
            if current:
                chunks.append(current)
                current = ""
            sub_limit = first_max_chars if not chunks else next_max_chars
            for sub in _split_long_piece(sentence, sub_limit):
                if not chunks:
                    chunks.append(sub)
                elif not current:
                    current = sub
                elif len(current) + len(sub) <= next_max_chars:
                    sep = " " if current[-1].isascii() and sub[0].isascii() else ""
                    current = f"{current}{sep}{sub}"
                else:
                    chunks.append(current)
                    current = sub
            continue

        if not current:
            current = sentence
            # Flush the first chunk quickly once it has enough text (~15+ chars)
            if not chunks and len(current) >= 15:
                chunks.append(current)
                current = ""
        elif len(current) + len(sentence) <= limit:
            sep = " " if current[-1].isascii() and sentence[0].isascii() else ""
            current = f"{current}{sep}{sentence}"
            if not chunks and len(current) >= 15:
                chunks.append(current)
                current = ""
        else:
            chunks.append(current)
            current = sentence

    if current:
        chunks.append(current)

    return [c for c in chunks if _SPEAKABLE_RE.search(c)]


async def synthesize_edge_chunk_bytes_async(
    text: str,
    voice: str,
    rate: str = "+0%",
    pitch: str = "+0Hz",
    connector: Any | None = None,
    edge_tts_module: Any | None = None,
    max_retries: int = SYNTH_MAX_RETRIES,
) -> bytes:
    """Synthesize a single chunk with edge-tts and return raw MP3 bytes.

    Retries transient WebSocket/IncompleteAudio disconnects automatically.
    """
    mod = edge_tts_module or _import_edge_tts()
    attempts = max(1, int(max_retries))
    last_exc: Exception | None = None

    for attempt in range(attempts):
        kwargs: dict[str, Any] = {
            "text": text,
            "voice": voice,
            "rate": rate,
            "pitch": pitch,
        }
        if connector is not None:
            kwargs["connector"] = connector
        try:
            communicate = mod.Communicate(**kwargs)
            buf = bytearray()
            async for chunk in communicate.stream():
                if chunk.get("type") == "audio":
                    buf.extend(chunk["data"])
            if not buf:
                raise RuntimeError("Microsoft Edge TTS 未回傳任何音訊資料。")
            return bytes(buf)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            last_exc = exc
            if attempt + 1 < attempts:
                await asyncio.sleep(0.15 * (attempt + 1))
                continue
            raise

    assert last_exc is not None
    raise last_exc


class _DummyConnector:
    """Fallback no-op connector used when connector_factory is mocked or unavailable."""

    async def close(self) -> None:
        return None


async def _write_mp3_to_winrt_stream(
    mp3_bytes: bytes,
    mem_stream_cls: Any,
    data_writer_cls: Any,
) -> Any:
    """Load MP3 bytes into a WinRT InMemoryRandomAccessStream for MediaPlayer."""
    stream = mem_stream_cls()
    writer = data_writer_cls(stream)
    writer.write_bytes(mp3_bytes)
    await writer.store_async()
    await writer.flush_async()
    writer.detach_stream()
    stream.seek(0)
    return stream


class EdgeTtsPlayer:
    """Thread-safe interruptible Edge Neural TTS streaming player using WinRT MediaPlayer."""

    def __init__(
        self,
        winrt_modules: dict[str, Any] | None = None,
        edge_tts_module: Any | None = None,
        connector_factory: Callable[[], Any] | None = None,
    ) -> None:
        self._winrt_modules = winrt_modules
        self._edge_tts_module = edge_tts_module
        self._connector_factory = connector_factory

        self._lock = threading.Lock()
        self._active_player: Any = None
        self._active_cancel_event: asyncio.Event | None = None
        self._active_chunk_done: asyncio.Event | None = None
        self._active_loop: asyncio.AbstractEventLoop | None = None
        self._stopped_flag = False

        # In-memory cache for instant replay & MP3 export
        self._cache_key: tuple[str, str, str, str] | None = None
        self._cached_chunks: list[bytes] = []
        self._cache_complete = False

    def _create_connector(self) -> Any:
        if self._connector_factory is not None:
            return self._connector_factory()
        if self._edge_tts_module is not None:
            # Injected mock edge_tts module in tests: avoid requiring real aiohttp loop
            return _DummyConnector()
        aiohttp = _import_aiohttp()
        return aiohttp.TCPConnector(limit=PREFETCH_CONCURRENCY)

    def stop(self) -> None:
        """Immediately stop playback and cancel in-flight synthesis (safe from any thread)."""
        with self._lock:
            self._stopped_flag = True
            player = self._active_player
            cancel_event = self._active_cancel_event
            chunk_done = self._active_chunk_done
            loop = self._active_loop

        if player is not None:
            try:
                player.pause()
                player.source = None
            except Exception:
                pass

        if loop is not None:
            if cancel_event is not None:
                try:
                    loop.call_soon_threadsafe(cancel_event.set)
                except RuntimeError:
                    pass
            if chunk_done is not None:
                try:
                    loop.call_soon_threadsafe(chunk_done.set)
                except RuntimeError:
                    pass

    async def speak_async(
        self,
        text: str,
        settings: TtsSettings,
        on_progress: Callable[[int, int], None] | None = None,
    ) -> None:
        """Stream-synthesize and play text with Edge TTS + WinRT MediaPlayer."""
        content = (text or "").strip()
        if not content:
            return

        cfg = settings.normalized()
        voice_id = cfg.edge_voice_id or DEFAULT_EDGE_VOICE_ID
        rate_str = format_edge_rate(cfg.rate)
        pitch_str = format_edge_pitch(cfg.pitch)

        chunks = split_text_for_streaming(content)
        if not chunks:
            return

        if cfg.interrupt_previous:
            self.stop()

        await self._play_chunks_streaming(
            content=content,
            chunks=chunks,
            voice_id=voice_id,
            rate_str=rate_str,
            pitch_str=pitch_str,
            volume=cfg.volume,
            use_cache=True,
            on_progress=on_progress,
        )

    async def preview_async(
        self,
        text: str,
        voice_id: str,
        rate: float = 1.0,
        pitch: float = 1.0,
        volume: float = 1.0,
    ) -> None:
        """Synthesize and play a short preview clip without overwriting main text cache."""
        content = (text or "").strip()
        if not content:
            return
        self.stop()
        rate_str = format_edge_rate(rate)
        pitch_str = format_edge_pitch(pitch)
        await self._play_chunks_streaming(
            content=content,
            chunks=[content],
            voice_id=voice_id or DEFAULT_EDGE_VOICE_ID,
            rate_str=rate_str,
            pitch_str=pitch_str,
            volume=max(0.0, min(1.0, float(volume))),
            use_cache=False,
            on_progress=None,
        )

    async def export_mp3_async(
        self,
        text: str,
        settings: TtsSettings,
        output_path: Path,
    ) -> Path:
        """Synthesize (or reuse in-memory cache) and write an MP3 file atomically."""
        content = (text or "").strip()
        if not content:
            raise ValueError("沒有可匯出的文字內容。")

        cfg = settings.normalized()
        voice_id = cfg.edge_voice_id or DEFAULT_EDGE_VOICE_ID
        rate_str = format_edge_rate(cfg.rate)
        pitch_str = format_edge_pitch(cfg.pitch)
        cache_key = (content, voice_id, rate_str, pitch_str)

        with self._lock:
            if (
                self._cache_key == cache_key
                and self._cache_complete
                and self._cached_chunks
            ):
                mp3_bytes = b"".join(self._cached_chunks)
                _atomic_write_bytes(output_path, mp3_bytes)
                return output_path

        chunks = split_text_for_streaming(content)
        if not chunks:
            raise ValueError("文字中沒有可朗讀的內容。")

        connector = self._create_connector()
        sem = asyncio.Semaphore(PREFETCH_CONCURRENCY)

        async def _synth_one(chunk_text: str) -> bytes:
            async with sem:
                return await synthesize_edge_chunk_bytes_async(
                    text=chunk_text,
                    voice=voice_id,
                    rate=rate_str,
                    pitch=pitch_str,
                    connector=connector,
                    edge_tts_module=self._edge_tts_module,
                )

        try:
            tasks = [asyncio.create_task(_synth_one(c)) for c in chunks]
            results: list[bytes] = await asyncio.gather(*tasks)
        finally:
            close_fn = getattr(connector, "close", None)
            if callable(close_fn):
                res = close_fn()
                if asyncio.iscoroutine(res):
                    await res

        with self._lock:
            self._cache_key = cache_key
            self._cached_chunks = list(results)
            self._cache_complete = True

        _atomic_write_bytes(output_path, b"".join(results))
        return output_path

    async def _play_chunks_streaming(
        self,
        content: str,
        chunks: list[str],
        voice_id: str,
        rate_str: str,
        pitch_str: str,
        volume: float,
        use_cache: bool,
        on_progress: Callable[[int, int], None] | None,
    ) -> None:
        mods = self._winrt_modules or import_winrt_playback()
        media_source_cls = mods["MediaSource"]
        media_player_cls = mods["MediaPlayer"]
        audio_category_enum = mods["MediaPlayerAudioCategory"]
        data_writer_cls = mods["DataWriter"]
        mem_stream_cls = mods["InMemoryRandomAccessStream"]

        cache_key = (content, voice_id, rate_str, pitch_str)
        cached_chunks: list[bytes] | None = None
        if use_cache:
            with self._lock:
                if (
                    self._cache_key == cache_key
                    and self._cache_complete
                    and self._cached_chunks
                ):
                    cached_chunks = list(self._cached_chunks)

        loop = asyncio.get_running_loop()
        cancel_event = asyncio.Event()
        chunk_done = asyncio.Event()
        failure_error: list[str] = []

        def _on_ended(_sender: Any, _args: Any) -> None:
            try:
                loop.call_soon_threadsafe(chunk_done.set)
            except RuntimeError:
                pass

        def _on_failed(_sender: Any, args: Any) -> None:
            msg = str(getattr(args, "error_message", "音訊播放失敗"))
            failure_error.append(msg)
            try:
                loop.call_soon_threadsafe(chunk_done.set)
            except RuntimeError:
                pass

        player = media_player_cls()
        if hasattr(player, "audio_category"):
            player.audio_category = audio_category_enum.SPEECH
        if hasattr(player, "volume"):
            player.volume = volume

        ended_token = player.add_media_ended(_on_ended)
        failed_token = (
            player.add_media_failed(_on_failed)
            if hasattr(player, "add_media_failed")
            else None
        )

        with self._lock:
            self._stopped_flag = False
            self._active_player = player
            self._active_cancel_event = cancel_event
            self._active_chunk_done = chunk_done
            self._active_loop = loop

        audio_q: asyncio.Queue[tuple[int, bytes | None, BaseException | None]] = (
            asyncio.Queue(maxsize=READY_QUEUE_MAXSIZE)
        )
        producer_task: asyncio.Task[None] | None = None
        active_stream: Any = None
        collected_chunks: list[bytes] = []
        total_chunks = len(cached_chunks) if cached_chunks is not None else len(chunks)

        async def _producer() -> None:
            connector = self._create_connector()
            sem = asyncio.Semaphore(PREFETCH_CONCURRENCY)
            in_flight: dict[int, asyncio.Task[bytes]] = {}

            async def _synth_one(chunk_text: str) -> bytes:
                async with sem:
                    return await synthesize_edge_chunk_bytes_async(
                        text=chunk_text,
                        voice=voice_id,
                        rate=rate_str,
                        pitch=pitch_str,
                        connector=connector,
                        edge_tts_module=self._edge_tts_module,
                    )

            def _schedule_ahead(start_idx: int) -> None:
                end_idx = min(len(chunks), start_idx + PREFETCH_CONCURRENCY)
                for i in range(start_idx, end_idx):
                    if i not in in_flight:
                        in_flight[i] = asyncio.create_task(_synth_one(chunks[i]))

            try:
                # Prioritize chunk 0 alone first so it connects immediately with zero
                # contention, then fill the prefetch window as soon as chunk 0 completes.
                if chunks:
                    in_flight[0] = asyncio.create_task(_synth_one(chunks[0]))

                for idx in range(len(chunks)):
                    if cancel_event.is_set():
                        return
                    if idx not in in_flight:
                        in_flight[idx] = asyncio.create_task(_synth_one(chunks[idx]))
                    task = in_flight[idx]
                    if idx > 0:
                        _schedule_ahead(idx + 1)

                    cancel_wait = asyncio.create_task(cancel_event.wait())
                    try:
                        await asyncio.wait(
                            {task, cancel_wait},
                            return_when=asyncio.FIRST_COMPLETED,
                        )
                    finally:
                        cancel_wait.cancel()
                        await asyncio.gather(cancel_wait, return_exceptions=True)

                    if cancel_event.is_set():
                        return

                    audio_bytes = await task
                    in_flight.pop(idx, None)
                    if cancel_event.is_set():
                        return

                    # Immediately begin prefetching upcoming chunks while chunk 0 starts playing
                    _schedule_ahead(idx + 1)

                    # Bounded put while staying responsive to cancel_event
                    put_task = asyncio.create_task(
                        audio_q.put((idx + 1, audio_bytes, None))
                    )
                    cancel_wait2 = asyncio.create_task(cancel_event.wait())
                    try:
                        done, _ = await asyncio.wait(
                            {put_task, cancel_wait2},
                            return_when=asyncio.FIRST_COMPLETED,
                        )
                        if cancel_wait2 in done and not put_task.done():
                            put_task.cancel()
                            await asyncio.gather(put_task, return_exceptions=True)
                            return
                        await put_task
                    finally:
                        cancel_wait2.cancel()
                        await asyncio.gather(cancel_wait2, return_exceptions=True)

                if not cancel_event.is_set():
                    await audio_q.put((0, None, None))
            except asyncio.CancelledError:
                return
            except Exception as exc:
                if not cancel_event.is_set():
                    try:
                        await audio_q.put((0, None, exc))
                    except Exception:
                        pass
            finally:
                for pending in list(in_flight.values()):
                    if not pending.done():
                        pending.cancel()
                if in_flight:
                    await asyncio.gather(*in_flight.values(), return_exceptions=True)
                in_flight.clear()
                close_fn = getattr(connector, "close", None)
                if callable(close_fn):
                    res = close_fn()
                    if asyncio.iscoroutine(res):
                        await res

        try:
            if cached_chunks is not None:
                # Replay directly from memory with zero network calls
                for idx, mp3_bytes in enumerate(cached_chunks, start=1):
                    if cancel_event.is_set():
                        break
                    if on_progress:
                        on_progress(idx, total_chunks)
                    active_stream = await self._play_single_mp3_chunk(
                        player=player,
                        media_source_cls=media_source_cls,
                        mem_stream_cls=mem_stream_cls,
                        data_writer_cls=data_writer_cls,
                        mp3_bytes=mp3_bytes,
                        prev_stream=active_stream,
                        chunk_done=chunk_done,
                        cancel_event=cancel_event,
                        failure_error=failure_error,
                    )
            else:
                producer_task = asyncio.create_task(_producer())
                while not cancel_event.is_set():
                    get_task = asyncio.create_task(audio_q.get())
                    cancel_wait = asyncio.create_task(cancel_event.wait())
                    try:
                        done, _ = await asyncio.wait(
                            {get_task, cancel_wait},
                            return_when=asyncio.FIRST_COMPLETED,
                        )
                        if cancel_wait in done and not get_task.done():
                            get_task.cancel()
                            await asyncio.gather(get_task, return_exceptions=True)
                            break
                        chunk_num, mp3_bytes, prod_exc = await get_task
                    finally:
                        cancel_wait.cancel()
                        await asyncio.gather(cancel_wait, return_exceptions=True)

                    if prod_exc is not None:
                        raise RuntimeError(
                            f"Edge TTS 語音合成失敗（請確認網路連線，或切換回本機離線語音）：{prod_exc}"
                        ) from prod_exc
                    if mp3_bytes is None:
                        break
                    if cancel_event.is_set():
                        break

                    collected_chunks.append(mp3_bytes)
                    if on_progress:
                        on_progress(chunk_num, total_chunks)

                    active_stream = await self._play_single_mp3_chunk(
                        player=player,
                        media_source_cls=media_source_cls,
                        mem_stream_cls=mem_stream_cls,
                        data_writer_cls=data_writer_cls,
                        mp3_bytes=mp3_bytes,
                        prev_stream=active_stream,
                        chunk_done=chunk_done,
                        cancel_event=cancel_event,
                        failure_error=failure_error,
                    )

                if (
                    use_cache
                    and not cancel_event.is_set()
                    and len(collected_chunks) == total_chunks
                    and total_chunks > 0
                ):
                    with self._lock:
                        self._cache_key = cache_key
                        self._cached_chunks = collected_chunks
                        self._cache_complete = True
        finally:
            cancel_event.set()
            if producer_task is not None:
                if not producer_task.done():
                    producer_task.cancel()
                await asyncio.gather(producer_task, return_exceptions=True)

            with self._lock:
                if self._active_player is player:
                    self._active_player = None
                    self._active_cancel_event = None
                    self._active_chunk_done = None
                    self._active_loop = None

            try:
                if hasattr(player, "remove_media_ended"):
                    player.remove_media_ended(ended_token)
                if failed_token is not None and hasattr(player, "remove_media_failed"):
                    player.remove_media_failed(failed_token)
                player.source = None
                if hasattr(player, "close"):
                    player.close()
            except Exception:
                pass
            if active_stream is not None:
                try:
                    if hasattr(active_stream, "close"):
                        active_stream.close()
                except Exception:
                    pass

    async def _play_single_mp3_chunk(
        self,
        player: Any,
        media_source_cls: Any,
        mem_stream_cls: Any,
        data_writer_cls: Any,
        mp3_bytes: bytes,
        prev_stream: Any,
        chunk_done: asyncio.Event,
        cancel_event: asyncio.Event,
        failure_error: list[str],
    ) -> Any:
        stream = await _write_mp3_to_winrt_stream(
            mp3_bytes, mem_stream_cls, data_writer_cls
        )
        source = media_source_cls.create_from_stream(stream, "audio/mpeg")
        chunk_done.clear()
        failure_error.clear()
        player.source = source

        # Close previous chunk stream now that player switched to the new source
        if prev_stream is not None:
            try:
                if hasattr(prev_stream, "close"):
                    prev_stream.close()
            except Exception:
                pass

        if cancel_event.is_set():
            return stream

        player.play()
        await chunk_done.wait()
        if failure_error and not self._stopped_flag and not cancel_event.is_set():
            raise RuntimeError(f"Edge 語音播放失敗: {failure_error[0]}")
        return stream


def _atomic_write_bytes(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_bytes(data)
    os.replace(tmp, path)
