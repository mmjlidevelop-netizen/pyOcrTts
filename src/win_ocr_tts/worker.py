"""Dedicated background asyncio thread for WinRT OCR, WinRT TTS, and Edge TTS execution.

Running all PyWinRT and aiohttp/edge-tts calls on a dedicated worker thread avoids
blocking the PySide6 GUI thread and prevents COM STA/MTA (RPC_E_CHANGED_MODE) conflicts
with Qt's main UI thread.
"""

from __future__ import annotations

import asyncio
import threading
from collections.abc import Callable
from pathlib import Path
from typing import Any

from PIL import Image

from .config import TtsSettings
from .edge_tts_engine import EdgeTtsPlayer, fetch_edge_voice_catalog_async
from .ocr import OcrLanguageInfo, OcrResult, list_ocr_languages, ocr_pil_image_async
from .tts import VoiceInfo, WinRTTtsPlayer, list_tts_voices


class WinRTWorker:
    """Manages a persistent background asyncio loop for OCR, WinRT TTS, and Edge TTS tasks."""

    def __init__(
        self,
        ocr_modules: dict[str, Any] | None = None,
        tts_modules: dict[str, Any] | None = None,
        edge_tts_module: Any | None = None,
        edge_playback_modules: dict[str, Any] | None = None,
    ) -> None:
        self._ocr_modules = ocr_modules
        self._tts_modules = tts_modules
        self._edge_tts_module = edge_tts_module
        self._player = WinRTTtsPlayer(winrt_modules=tts_modules)
        self._edge_player = EdgeTtsPlayer(
            winrt_modules=edge_playback_modules,
            edge_tts_module=edge_tts_module,
        )
        self._loop: asyncio.AbstractEventLoop | None = None
        self._thread: threading.Thread | None = None
        self._ready = threading.Event()
        self._gen_lock = threading.Lock()
        self._generation = 0

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._ready.clear()
        self._thread = threading.Thread(
            target=self._run_loop, name="WinRTWorker", daemon=True
        )
        self._thread.start()
        self._ready.wait(timeout=5.0)

    def _run_loop(self) -> None:
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        self._loop = loop
        self._ready.set()
        try:
            loop.run_forever()
        finally:
            pending = asyncio.all_tasks(loop)
            for task in pending:
                task.cancel()
            if pending:
                loop.run_until_complete(
                    asyncio.gather(*pending, return_exceptions=True)
                )
            loop.close()

    def shutdown(self) -> None:
        self.stop_speaking()
        loop = self._loop
        if loop is not None and loop.is_running():
            loop.call_soon_threadsafe(loop.stop)
        if self._thread is not None:
            self._thread.join(timeout=3.0)
            self._thread = None
        self._loop = None

    def _next_generation(self) -> int:
        with self._gen_lock:
            self._generation += 1
            return self._generation

    def _is_current(self, gen: int) -> bool:
        with self._gen_lock:
            return gen == self._generation

    def _stop_all_players(self) -> None:
        self._player.stop()
        self._edge_player.stop()

    def stop_speaking(self) -> None:
        """Immediately stop any active speech and cancel pending speech generations."""
        self._next_generation()
        self._stop_all_players()

    async def _speak_with_engine(
        self,
        text: str,
        tts_settings: TtsSettings,
        on_progress: Callable[[int, int], None] | None = None,
    ) -> None:
        cfg = tts_settings.normalized()
        if cfg.engine == "edge":
            await self._edge_player.speak_async(text, cfg, on_progress=on_progress)
        else:
            await self._player.speak_async(text, cfg)

    def query_capabilities(
        self,
        on_done: Callable[[list[OcrLanguageInfo], list[VoiceInfo]], None],
        on_error: Callable[[str], None],
    ) -> None:
        """Query installed Windows OCR languages and TTS voices on the worker thread."""
        self._ensure_started()

        async def _task() -> None:
            try:
                langs = list_ocr_languages(winrt_modules=self._ocr_modules)
                voices = list_tts_voices(winrt_modules=self._tts_modules)
                on_done(langs, voices)
            except Exception as exc:
                on_error(str(exc))

        assert self._loop is not None
        asyncio.run_coroutine_threadsafe(_task(), self._loop)

    def fetch_edge_voices(
        self,
        on_done: Callable[[list[dict[str, str]]], None],
        on_error: Callable[[str], None],
    ) -> None:
        """Fetch all Microsoft Edge Neural voices asynchronously on the worker thread."""
        self._ensure_started()

        async def _task() -> None:
            try:
                catalog = await fetch_edge_voice_catalog_async(
                    edge_tts_module=self._edge_tts_module
                )
                on_done(catalog)
            except Exception as exc:
                on_error(str(exc))

        assert self._loop is not None
        asyncio.run_coroutine_threadsafe(_task(), self._loop)

    def preview_edge_voice(
        self,
        text: str,
        voice_id: str,
        rate: float,
        pitch: float,
        volume: float,
        on_started: Callable[[str], None] | None = None,
        on_finished: Callable[[], None] | None = None,
        on_error: Callable[[str], None] | None = None,
    ) -> None:
        """Play a short Edge TTS preview clip (interrupting any active speech)."""
        self._ensure_started()
        gen = self._next_generation()
        self._stop_all_players()

        async def _task() -> None:
            try:
                content = (text or "").strip()
                if not content or not self._is_current(gen):
                    return
                if on_started:
                    on_started(content)
                await self._edge_player.preview_async(
                    text=content,
                    voice_id=voice_id,
                    rate=rate,
                    pitch=pitch,
                    volume=volume,
                )
                if on_finished and self._is_current(gen):
                    on_finished()
            except Exception as exc:
                if on_error and self._is_current(gen):
                    on_error(str(exc))

        assert self._loop is not None
        asyncio.run_coroutine_threadsafe(_task(), self._loop)

    def submit_export_mp3(
        self,
        text: str,
        tts_settings: TtsSettings,
        output_path: Path,
        on_done: Callable[[Path], None] | None = None,
        on_error: Callable[[str], None] | None = None,
    ) -> None:
        """Export text to an MP3 file using Edge TTS (reusing memory cache when available)."""
        self._ensure_started()

        async def _task() -> None:
            try:
                saved = await self._edge_player.export_mp3_async(
                    text=text,
                    settings=tts_settings,
                    output_path=output_path,
                )
                if on_done:
                    on_done(saved)
            except Exception as exc:
                if on_error:
                    on_error(str(exc))

        assert self._loop is not None
        asyncio.run_coroutine_threadsafe(_task(), self._loop)

    def submit_ocr(
        self,
        image: Image.Image,
        ocr_language: str,
        clean_cjk_spaces: bool,
        tts_settings: TtsSettings,
        speak_after: bool,
        on_ocr_done: Callable[[OcrResult], None],
        on_tts_started: Callable[[str], None] | None = None,
        on_tts_progress: Callable[[int, int], None] | None = None,
        on_tts_finished: Callable[[], None] | None = None,
        on_error: Callable[[str], None] | None = None,
    ) -> None:
        """Run OCR on the given PIL image and optionally speak the result."""
        self._ensure_started()
        gen = self._next_generation()
        if speak_after and tts_settings.interrupt_previous:
            self._stop_all_players()

        async def _task() -> None:
            try:
                result = await ocr_pil_image_async(
                    image=image,
                    language=ocr_language or None,
                    clean_cjk_spaces=clean_cjk_spaces,
                    winrt_modules=self._ocr_modules,
                )
                on_ocr_done(result)

                if (
                    speak_after
                    and tts_settings.auto_speak
                    and result.text.strip()
                    and self._is_current(gen)
                ):
                    if on_tts_started:
                        on_tts_started(result.text)
                    await self._speak_with_engine(
                        result.text,
                        tts_settings,
                        on_progress=on_tts_progress,
                    )
                    if on_tts_finished and self._is_current(gen):
                        on_tts_finished()
            except Exception as exc:
                if on_error:
                    on_error(str(exc))

        assert self._loop is not None
        asyncio.run_coroutine_threadsafe(_task(), self._loop)

    def submit_speak(
        self,
        text: str,
        tts_settings: TtsSettings,
        on_started: Callable[[str], None] | None = None,
        on_progress: Callable[[int, int], None] | None = None,
        on_finished: Callable[[], None] | None = None,
        on_error: Callable[[str], None] | None = None,
    ) -> None:
        """Speak text directly using the configured TTS engine (WinRT or Edge)."""
        self._ensure_started()
        gen = self._next_generation()
        if tts_settings.interrupt_previous:
            self._stop_all_players()

        async def _task() -> None:
            try:
                content = (text or "").strip()
                if not content or not self._is_current(gen):
                    return
                if on_started:
                    on_started(content)
                await self._speak_with_engine(
                    content,
                    tts_settings,
                    on_progress=on_progress,
                )
                if on_finished and self._is_current(gen):
                    on_finished()
            except Exception as exc:
                if on_error:
                    on_error(str(exc))

        assert self._loop is not None
        asyncio.run_coroutine_threadsafe(_task(), self._loop)

    def _ensure_started(self) -> None:
        if self._loop is None or self._thread is None or not self._thread.is_alive():
            self.start()
