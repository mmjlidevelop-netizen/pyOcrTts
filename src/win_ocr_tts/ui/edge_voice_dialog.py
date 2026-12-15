"""PySide6 modal dialog to search, preview, add, and remove Microsoft Edge Neural voices."""

from __future__ import annotations

from collections.abc import Callable

from PySide6.QtCore import QObject, Qt, Signal
from PySide6.QtGui import QCloseEvent
from PySide6.QtWidgets import (
    QAbstractItemView,
    QComboBox,
    QDialog,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from ..edge_tts_engine import (
    EdgeVoiceEntry,
    filter_edge_catalog,
    preview_sample_for_locale,
)
from ..worker import WinRTWorker


class _DialogSignalBridge(QObject):
    """Marshals background WinRTWorker callbacks safely onto the Qt main thread."""

    catalog_loaded = Signal(object)
    catalog_error = Signal(str)
    preview_started = Signal(int, str)
    preview_finished = Signal(int)
    preview_error = Signal(int, str)


class EdgeVoiceBrowserDialog(QDialog):
    """Search, filter, preview, add, and remove Microsoft Edge online Neural voices."""

    def __init__(
        self,
        worker: WinRTWorker,
        get_current_voices: Callable[[], list[EdgeVoiceEntry]],
        on_add_voice: Callable[[str, str], None],
        on_remove_voice: Callable[[str], None],
        get_tts_params: Callable[[], tuple[float, float, float]],
        initial_catalog: list[dict[str, str]] | None = None,
        on_catalog_loaded: Callable[[list[dict[str, str]]], None] | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._worker = worker
        self._get_current_voices = get_current_voices
        self._on_add_voice = on_add_voice
        self._on_remove_voice = on_remove_voice
        self._get_tts_params = get_tts_params
        self._on_catalog_loaded_cb = on_catalog_loaded

        self._catalog: list[dict[str, str]] = (
            list(initial_catalog) if initial_catalog else []
        )
        self._filtered: list[dict[str, str]] = []
        self._closed = False
        self._preview_req_id = 0

        self._bridge = _DialogSignalBridge(self)
        self._bridge.catalog_loaded.connect(self._handle_catalog_loaded)
        self._bridge.catalog_error.connect(self._handle_catalog_error)
        self._bridge.preview_started.connect(self._handle_preview_started)
        self._bridge.preview_finished.connect(self._handle_preview_finished)
        self._bridge.preview_error.connect(self._handle_preview_error)

        self.setWindowTitle("瀏覽與管理 Microsoft Edge 神經語音")
        self.resize(820, 520)
        self.setMinimumSize(660, 420)
        self.setModal(True)

        self._build_ui()

        if self._catalog:
            self._populate_locales()
            self._refresh_table()
        else:
            self._load_catalog_async()

    def _build_ui(self) -> None:
        layout = QVBoxLayout(self)
        layout.setContentsMargins(14, 14, 14, 12)
        layout.setSpacing(10)

        # Search & locale filter bar
        filter_row = QHBoxLayout()
        filter_row.setSpacing(8)
        filter_row.addWidget(QLabel("搜尋："))
        self._txt_search = QLineEdit()
        self._txt_search.setPlaceholderText(
            "輸入語音名稱、ID、語系（如 zh-TW、ja-JP、en-US）或性別..."
        )
        self._txt_search.textChanged.connect(self._refresh_table)
        filter_row.addWidget(self._txt_search, stretch=1)

        filter_row.addWidget(QLabel("語系："))
        self._combo_locale = QComboBox()
        self._combo_locale.setMinimumWidth(120)
        self._combo_locale.addItem("全部語系", "All")
        self._combo_locale.currentIndexChanged.connect(self._refresh_table)
        filter_row.addWidget(self._combo_locale)
        layout.addLayout(filter_row)

        # Voices table
        self._table = QTableWidget(0, 5)
        self._table.setHorizontalHeaderLabels(
            ["語音名稱", "語音 ID", "語系", "性別", "狀態"]
        )
        self._table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self._table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self._table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self._table.verticalHeader().setVisible(False)
        self._table.setAlternatingRowColors(False)

        header = self._table.horizontalHeader()
        header.setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        header.setSectionResizeMode(1, QHeaderView.ResizeMode.ResizeToContents)
        header.setSectionResizeMode(2, QHeaderView.ResizeMode.ResizeToContents)
        header.setSectionResizeMode(3, QHeaderView.ResizeMode.ResizeToContents)
        header.setSectionResizeMode(4, QHeaderView.ResizeMode.ResizeToContents)

        self._table.itemSelectionChanged.connect(self._update_buttons)
        self._table.itemDoubleClicked.connect(lambda _item: self._on_add_clicked())
        layout.addWidget(self._table, stretch=1)

        # Action bar
        btn_row = QHBoxLayout()
        btn_row.setSpacing(8)

        self._btn_preview = QPushButton("試聽")
        self._btn_preview.setEnabled(False)
        self._btn_preview.clicked.connect(self._on_preview_clicked)
        btn_row.addWidget(self._btn_preview)

        self._btn_stop_preview = QPushButton("停止試聽")
        self._btn_stop_preview.clicked.connect(self._stop_preview)
        btn_row.addWidget(self._btn_stop_preview)

        self._btn_add = QPushButton("＋ 新增語音")
        self._btn_add.setObjectName("primaryBtn")
        self._btn_add.setEnabled(False)
        self._btn_add.clicked.connect(self._on_add_clicked)
        btn_row.addWidget(self._btn_add)

        self._btn_remove = QPushButton("移除")
        self._btn_remove.setObjectName("dangerBtn")
        self._btn_remove.setEnabled(False)
        self._btn_remove.clicked.connect(self._on_remove_clicked)
        btn_row.addWidget(self._btn_remove)

        btn_row.addStretch(1)

        self._btn_close = QPushButton("關閉")
        self._btn_close.clicked.connect(self.close)
        btn_row.addWidget(self._btn_close)
        layout.addLayout(btn_row)

        # Info bar
        self._lbl_info = QLabel("正在從 Microsoft Edge TTS 載入完整線上語音清單...")
        self._lbl_info.setObjectName("hintLabel")
        self._lbl_info.setWordWrap(True)
        layout.addWidget(self._lbl_info)

    def _load_catalog_async(self) -> None:
        self._lbl_info.setText("正在從 Microsoft Edge TTS 載入完整線上語音清單...")
        self._worker.fetch_edge_voices(
            on_done=lambda catalog: self._bridge.catalog_loaded.emit(catalog),
            on_error=lambda err: self._bridge.catalog_error.emit(err),
        )

    def _handle_catalog_loaded(self, catalog: list[dict[str, str]]) -> None:
        if self._closed:
            return
        self._catalog = list(catalog)
        if self._on_catalog_loaded_cb is not None:
            self._on_catalog_loaded_cb(self._catalog)
        self._populate_locales()
        self._refresh_table()

    def _handle_catalog_error(self, error_message: str) -> None:
        if self._closed:
            return
        self._lbl_info.setText("載入線上語音清單失敗，請確認網際網路連線。")
        QMessageBox.warning(
            self,
            "載入語音清單失敗",
            f"無法從 Microsoft Edge TTS 取得語音清單，請確認網路連線。\n\n詳細資訊：\n{error_message}",
        )

    def _populate_locales(self) -> None:
        prev_locale = str(self._combo_locale.currentData() or "All")
        self._combo_locale.blockSignals(True)
        try:
            self._combo_locale.clear()
            self._combo_locale.addItem("全部語系", "All")
            locales = sorted(
                {item["locale"] for item in self._catalog if item.get("locale")}
            )
            for loc in locales:
                self._combo_locale.addItem(loc, loc)
            idx = self._combo_locale.findData(prev_locale)
            self._combo_locale.setCurrentIndex(idx if idx >= 0 else 0)
        finally:
            self._combo_locale.blockSignals(False)

    def _voice_source_map(self) -> dict[str, str]:
        return {entry.id: entry.source for entry in self._get_current_voices()}

    def _selected_item(self) -> dict[str, str] | None:
        row = self._table.currentRow()
        if 0 <= row < len(self._filtered):
            return self._filtered[row]
        return None

    def _refresh_table(self) -> None:
        selected = self._selected_item()
        selected_id = selected["id"] if selected else None

        locale_val = str(self._combo_locale.currentData() or "All")
        self._filtered = filter_edge_catalog(
            self._catalog,
            query=self._txt_search.text(),
            locale=locale_val,
        )
        source_map = self._voice_source_map()

        self._table.setRowCount(len(self._filtered))
        reselect_row = -1
        for row_idx, item in enumerate(self._filtered):
            source = source_map.get(item["id"])
            status = (
                "內建預設"
                if source == "default"
                else ("已新增" if source == "custom" else "")
            )
            values = (
                item.get("label", ""),
                item.get("id", ""),
                item.get("locale", ""),
                item.get("gender", ""),
                status,
            )
            for col_idx, val in enumerate(values):
                cell = QTableWidgetItem(val)
                if col_idx == 4:
                    cell.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
                self._table.setItem(row_idx, col_idx, cell)
            if item["id"] == selected_id:
                reselect_row = row_idx

        if reselect_row >= 0:
            self._table.selectRow(reselect_row)

        self._lbl_info.setText(
            f"顯示 {len(self._filtered)} / {len(self._catalog)} 種 Microsoft Edge 神經語音。"
            "新增的自訂語音會保存於程式設定檔中。"
        )
        self._update_buttons()

    def _update_buttons(self) -> None:
        item = self._selected_item()
        if item is None:
            self._btn_preview.setEnabled(False)
            self._btn_add.setEnabled(False)
            self._btn_remove.setEnabled(False)
            return

        source = self._voice_source_map().get(item["id"])
        self._btn_preview.setEnabled(True)
        self._btn_add.setEnabled(source is None)
        self._btn_remove.setEnabled(source == "custom")

    def _on_preview_clicked(self) -> None:
        item = self._selected_item()
        if item is None:
            return
        self._preview_req_id += 1
        req_id = self._preview_req_id
        sample_text = preview_sample_for_locale(item.get("locale", ""))
        rate, pitch, volume = self._get_tts_params()
        label = item.get("label", item["id"])
        self._lbl_info.setText(f"正在合成並試聽：{label}...")
        self._worker.preview_edge_voice(
            text=sample_text,
            voice_id=item["id"],
            rate=rate,
            pitch=pitch,
            volume=volume,
            on_started=lambda _t, rid=req_id, lbl=label: self._bridge.preview_started.emit(
                rid, lbl
            ),
            on_finished=lambda rid=req_id: self._bridge.preview_finished.emit(rid),
            on_error=lambda err, rid=req_id: self._bridge.preview_error.emit(rid, err),
        )

    def _stop_preview(self) -> None:
        self._preview_req_id += 1
        self._worker.stop_speaking()
        self._lbl_info.setText("已停止試聽。")

    def _handle_preview_started(self, req_id: int, label: str) -> None:
        if self._closed or req_id != self._preview_req_id:
            return
        self._lbl_info.setText(f"正在試聽：{label}")

    def _handle_preview_finished(self, req_id: int) -> None:
        if self._closed or req_id != self._preview_req_id:
            return
        self._lbl_info.setText("試聽完成。")

    def _handle_preview_error(self, req_id: int, error_message: str) -> None:
        if self._closed or req_id != self._preview_req_id:
            return
        self._lbl_info.setText("試聽失敗。")
        QMessageBox.warning(self, "語音試聽失敗", error_message)

    def _on_add_clicked(self) -> None:
        item = self._selected_item()
        if item is None:
            return
        if item["id"] in self._voice_source_map():
            return
        self._on_add_voice(item["label"], item["id"])
        self._refresh_table()
        self._lbl_info.setText(f"已新增語音：{item['label']}")

    def _on_remove_clicked(self) -> None:
        item = self._selected_item()
        if item is None:
            return
        if self._voice_source_map().get(item["id"]) != "custom":
            return
        self._on_remove_voice(item["id"])
        self._refresh_table()
        self._lbl_info.setText(f"已移除自訂語音：{item['label']}")

    def closeEvent(self, event: QCloseEvent) -> None:
        self._closed = True
        self._preview_req_id += 1
        self._worker.stop_speaking()
        super().closeEvent(event)
