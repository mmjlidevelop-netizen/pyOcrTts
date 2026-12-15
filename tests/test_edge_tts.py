"""Offline unit tests for Edge TTS streaming, caching, MP3 export, and voice catalog."""

from __future__ import annotations

import asyncio
import threading
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from win_ocr_tts.config import DEFAULT_EDGE_VOICE_ID, TtsSettings
from win_ocr_tts.edge_tts_engine import (
    DEFAULT_EDGE_VOICES,
    EdgeTtsPlayer,
    fetch_edge_voice_catalog_async,
    filter_edge_catalog,
    format_edge_pitch,
    format_edge_rate,
    merge_edge_voices,
    preview_sample_for_locale,
    split_text_for_streaming,
)
from win_ocr_tts.worker import WinRTWorker


def _make_mock_edge_playback_modules(
    records: dict[str, Any],
    play_delay_sec: float = 0.0,
) -> dict[str, Any]:
    """Mock WinRT MediaPlayer + InMemoryRandomAccessStream + DataWriter for audio/mpeg."""

    class FakeStream:
        def __init__(self) -> None:
            self.data = bytearray()
            self.position = 0
            self.closed = False

        def seek(self, pos: int) -> None:
            self.position = pos

        def close(self) -> None:
            self.closed = True
            records["streams_closed"] = records.get("streams_closed", 0) + 1

    class FakeDataWriter:
        def __init__(self, stream: FakeStream) -> None:
            self._stream = stream

        def write_bytes(self, data: bytes) -> None:
            self._stream.data.extend(data)

        async def store_async(self) -> int:
            return len(self._stream.data)

        async def flush_async(self) -> bool:
            return True

        def detach_stream(self) -> FakeStream:
            return self._stream

    class FakeMediaSource:
        @staticmethod
        def create_from_stream(stream: FakeStream, content_type: str) -> Any:
            records.setdefault("content_types", []).append(content_type)
            return SimpleNamespace(stream=stream, content_type=content_type)

    class FakeMediaPlayer:
        def __init__(self) -> None:
            self.audio_category = None
            self.volume = 1.0
            self.source: Any = None
            self._ended_cb: Any = None
            self._timer: threading.Timer | None = None

        def add_media_ended(self, cb: Any) -> int:
            self._ended_cb = cb
            return 1

        def add_media_failed(self, _cb: Any) -> int:
            return 2

        def remove_media_ended(self, _token: int) -> None:
            self._ended_cb = None

        def remove_media_failed(self, _token: int) -> None:
            pass

        def play(self) -> None:
            assert self.source is not None
            payload = bytes(self.source.stream.data)
            records.setdefault("played_chunks", []).append(payload)
            records["last_volume"] = self.volume
            if play_delay_sec > 0:
                cb = self._ended_cb
                self._timer = threading.Timer(play_delay_sec, lambda: cb and cb(self, None))
                self._timer.start()
            elif self._ended_cb:
                self._ended_cb(self, None)

        def pause(self) -> None:
            records["paused"] = True
            if self._timer is not None:
                self._timer.cancel()

        def close(self) -> None:
            records["player_closed"] = True
            if self._timer is not None:
                self._timer.cancel()

    return {
        "MediaSource": FakeMediaSource,
        "MediaPlayer": FakeMediaPlayer,
        "MediaPlayerAudioCategory": SimpleNamespace(SPEECH=1),
        "DataWriter": FakeDataWriter,
        "InMemoryRandomAccessStream": FakeStream,
    }


def _make_mock_edge_tts_module(
    records: dict[str, Any],
    catalog: list[dict[str, Any]] | None = None,
    synth_delay_sec: float = 0.0,
) -> Any:
    class FakeCommunicate:
        def __init__(
            self,
            text: str,
            voice: str,
            rate: str = "+0%",
            pitch: str = "+0Hz",
            connector: Any = None,
        ) -> None:
            self._text = text
            self._voice = voice
            self._rate = rate
            self._pitch = pitch
            self._connector = connector

        async def stream(self):
            if synth_delay_sec > 0:
                await asyncio.sleep(synth_delay_sec)
            records.setdefault("synth_calls", []).append(
                {
                    "text": self._text,
                    "voice": self._voice,
                    "rate": self._rate,
                    "pitch": self._pitch,
                }
            )
            yield {"type": "audio", "data": f"MP3[{self._text}]".encode("utf-8")}
            yield {"type": "WordBoundary", "text": self._text}

    raw_catalog = catalog if catalog is not None else [
        {
            "ShortName": "zh-TW-HsiaoChenNeural",
            "FriendlyName": "Microsoft 曉臻 Online (Natural) - Chinese (Taiwan)",
            "Locale": "zh-TW",
            "Gender": "Female",
            "Status": "GA",
        },
        {
            "ShortName": "ja-JP-NanamiNeural",
            "FriendlyName": "Microsoft Nanami Online (Natural) - Japanese (Japan)",
            "Locale": "ja-JP",
            "Gender": "Female",
            "Status": "GA",
        },
        {
            "ShortName": "en-US-OldDeprecatedNeural",
            "FriendlyName": "Deprecated Voice",
            "Locale": "en-US",
            "Gender": "Male",
            "Status": "Deprecated",
        },
    ]

    async def list_voices() -> list[dict[str, Any]]:
        return raw_catalog

    return SimpleNamespace(Communicate=FakeCommunicate, list_voices=list_voices)


def test_default_edge_voices_has_two_tw_two_cn_two_en() -> None:
    ids = [vid for _label, vid in DEFAULT_EDGE_VOICES]
    assert len(ids) == 6
    assert sum(1 for vid in ids if vid.startswith("zh-TW-")) == 2
    assert sum(1 for vid in ids if vid.startswith("zh-CN-")) == 2
    assert sum(1 for vid in ids if vid.startswith("en-US-")) == 2
    assert DEFAULT_EDGE_VOICE_ID in ids


def test_format_edge_rate_and_pitch_clamping() -> None:
    assert format_edge_rate(0.5) == "-50%"
    assert format_edge_rate(1.0) == "+0%"
    assert format_edge_rate(1.5) == "+50%"
    assert format_edge_rate(2.0) == "+100%"
    assert format_edge_rate(3.0) == "+100%"  # Clamped to Edge's reliable upper bound

    assert format_edge_pitch(0.5) == "-25Hz"
    assert format_edge_pitch(1.0) == "+0Hz"
    assert format_edge_pitch(1.2) == "+10Hz"
    assert format_edge_pitch(2.0) == "+50Hz"


def test_split_text_for_streaming_1000_plus_chars_starts_with_short_chunk() -> None:
    # Build a 1200+ character article mixing Chinese and English sentences
    sentence = "這是一段用來測試長篇文章低延遲串流朗讀的範例句子，確保第一句能夠立刻開始發聲。"
    long_article = (sentence * 35) + "\nHello world! This tests English sentence boundaries as well."
    assert len(long_article) > 1200

    chunks = split_text_for_streaming(long_article)
    assert len(chunks) >= 10
    # First chunk must be short (<= 40 chars) for rapid time-to-first-audio
    assert len(chunks[0]) <= 40
    # Every subsequent chunk stays bounded for smooth streaming
    assert all(len(c) <= 120 for c in chunks[1:])
    # Punctuation-only input returns empty list
    assert split_text_for_streaming("   ... ！？  ") == []


def test_merge_filter_and_preview_edge_voices() -> None:
    merged = merge_edge_voices(
        [
            {"label": "Duplicate HsiaoChen", "id": "zh-TW-HsiaoChenNeural"},
            {"label": "Microsoft Nanami", "id": "ja-JP-NanamiNeural"},
            {"label": "Microsoft Nanami", "id": "ja-JP-KeitaNeural"},
        ]
    )
    ids = [v.id for v in merged]
    assert ids.count("zh-TW-HsiaoChenNeural") == 1
    assert "ja-JP-NanamiNeural" in ids
    assert "ja-JP-KeitaNeural" in ids

    # Colliding labels get disambiguated with their voice ID
    labels_by_id = {v.id: v.label for v in merged}
    assert labels_by_id["ja-JP-NanamiNeural"] == "Microsoft Nanami (ja-JP-NanamiNeural)"
    assert labels_by_id["ja-JP-KeitaNeural"] == "Microsoft Nanami (ja-JP-KeitaNeural)"

    records: dict[str, Any] = {}
    edge_mod = _make_mock_edge_tts_module(records)
    catalog = asyncio.run(fetch_edge_voice_catalog_async(edge_tts_module=edge_mod))
    # Deprecated voices must be excluded
    assert [c["id"] for c in catalog] == ["ja-JP-NanamiNeural", "zh-TW-HsiaoChenNeural"]
    assert len(filter_edge_catalog(catalog, locale="ja-JP")) == 1
    assert len(filter_edge_catalog(catalog, query="hsiao")) == 1

    assert "試聽" in preview_sample_for_locale("zh-TW")
    assert "preview" in preview_sample_for_locale("en-US").lower()
    assert len(preview_sample_for_locale("xx-YY")) > 0


def test_edge_player_streaming_cache_hit_and_mp3_export(tmp_path: Path) -> None:
    playback_records: dict[str, Any] = {}
    synth_records: dict[str, Any] = {}
    playback_mods = _make_mock_edge_playback_modules(playback_records)
    edge_mod = _make_mock_edge_tts_module(synth_records)

    player = EdgeTtsPlayer(winrt_modules=playback_mods, edge_tts_module=edge_mod)
    text = (
        "第一段文字用來驗證快速開始播放的功能。"
        "第二段文字會在背景預先合成並依序銜接播放。"
        "第三段文字完成後應自動寫入記憶體快取供重播與匯出使用。"
    )
    settings = TtsSettings(
        engine="edge",
        edge_voice_id="zh-TW-HsiaoChenNeural",
        rate=1.25,
        pitch=1.1,
        volume=0.75,
    )

    progress_events: list[tuple[int, int]] = []
    asyncio.run(
        player.speak_async(
            text, settings, on_progress=lambda cur, tot: progress_events.append((cur, tot))
        )
    )

    expected_chunks = split_text_for_streaming(text)
    assert len(expected_chunks) >= 2
    assert len(synth_records["synth_calls"]) == len(expected_chunks)
    assert synth_records["synth_calls"][0]["rate"] == "+25%"
    assert synth_records["synth_calls"][0]["pitch"] == "+5Hz"
    assert playback_records["played_chunks"] == [
        f"MP3[{c}]".encode("utf-8") for c in expected_chunks
    ]
    assert playback_records["content_types"] == ["audio/mpeg"] * len(expected_chunks)
    assert playback_records["last_volume"] == pytest.approx(0.75)
    assert progress_events == [(i + 1, len(expected_chunks)) for i in range(len(expected_chunks))]

    # Second identical speak hits in-memory cache -> zero extra synthesis calls!
    playback_records["played_chunks"].clear()
    asyncio.run(player.speak_async(text, settings))
    assert len(synth_records["synth_calls"]) == len(expected_chunks)
    assert len(playback_records["played_chunks"]) == len(expected_chunks)

    # Exporting MP3 for the same text also reuses in-memory cache (still zero extra calls)
    out_cached = tmp_path / "cached.mp3"
    asyncio.run(player.export_mp3_async(text, settings, out_cached))
    assert len(synth_records["synth_calls"]) == len(expected_chunks)
    assert out_cached.read_bytes() == b"".join(
        f"MP3[{c}]".encode("utf-8") for c in expected_chunks
    )

    # Exporting MP3 for brand new text synthesizes concurrently and writes atomically
    out_new = tmp_path / "new_export.mp3"
    asyncio.run(player.export_mp3_async("全新匯出測試。", settings, out_new))
    assert out_new.read_bytes() == "MP3[全新匯出測試。]".encode("utf-8")


def test_edge_player_stop_interrupts_mid_stream() -> None:
    playback_records: dict[str, Any] = {}
    synth_records: dict[str, Any] = {}
    playback_mods = _make_mock_edge_playback_modules(playback_records, play_delay_sec=0.35)
    edge_mod = _make_mock_edge_tts_module(synth_records, synth_delay_sec=0.01)

    player = EdgeTtsPlayer(winrt_modules=playback_mods, edge_tts_module=edge_mod)
    text = ("這是一段很長的測試句子用來驗證中途停止功能。" * 6)
    settings = TtsSettings(engine="edge", edge_voice_id="zh-TW-HsiaoChenNeural")

    async def _run_and_stop() -> None:
        speak_task = asyncio.create_task(player.speak_async(text, settings))
        # Wait until first chunk begins playing, then interrupt
        for _ in range(50):
            if playback_records.get("played_chunks"):
                break
            await asyncio.sleep(0.01)
        player.stop()
        await asyncio.wait_for(speak_task, timeout=2.0)

    asyncio.run(_run_and_stop())
    assert playback_records.get("paused") is True
    assert len(playback_records["played_chunks"]) == 1
    assert playback_records.get("player_closed") is True


def test_worker_routes_edge_engine_catalog_preview_and_mp3_export(tmp_path: Path) -> None:
    playback_records: dict[str, Any] = {}
    synth_records: dict[str, Any] = {}
    playback_mods = _make_mock_edge_playback_modules(playback_records)
    edge_mod = _make_mock_edge_tts_module(synth_records)

    worker = WinRTWorker(
        edge_tts_module=edge_mod,
        edge_playback_modules=playback_mods,
    )
    worker.start()
    try:
        # 1. Speak via Edge engine
        done = threading.Event()
        errors: list[str] = []
        worker.submit_speak(
            text="Worker Edge 測試。",
            tts_settings=TtsSettings(engine="edge", edge_voice_id="en-US-JennyNeural"),
            on_finished=done.set,
            on_error=lambda err: (errors.append(err), done.set()),
        )
        assert done.wait(timeout=5.0)
        assert not errors
        assert synth_records["synth_calls"][-1]["voice"] == "en-US-JennyNeural"
        assert playback_records["played_chunks"] == ["MP3[Worker Edge 測試。]".encode("utf-8")]

        # 2. Fetch catalog
        cat_done = threading.Event()
        catalog_box: list[list[dict[str, str]]] = []
        worker.fetch_edge_voices(
            on_done=lambda c: (catalog_box.append(c), cat_done.set()),
            on_error=lambda err: (errors.append(err), cat_done.set()),
        )
        assert cat_done.wait(timeout=5.0)
        assert not errors
        assert len(catalog_box[0]) == 2

        # 3. Export MP3
        exp_done = threading.Event()
        mp3_file = tmp_path / "worker_out.mp3"
        worker.submit_export_mp3(
            text="匯出測試。",
            tts_settings=TtsSettings(engine="edge", edge_voice_id="zh-CN-XiaoxiaoNeural"),
            output_path=mp3_file,
            on_done=lambda _p: exp_done.set(),
            on_error=lambda err: (errors.append(err), exp_done.set()),
        )
        assert exp_done.wait(timeout=5.0)
        assert not errors
        assert mp3_file.exists()
        assert mp3_file.read_bytes() == "MP3[匯出測試。]".encode("utf-8")
    finally:
        worker.shutdown()
