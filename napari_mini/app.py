from __future__ import annotations

import time
import threading
import json
import traceback
from dataclasses import dataclass
from typing import Dict, List, Tuple, Optional
from pathlib import Path
from dataclasses import fields

from matplotlib import text
from matplotlib.pyplot import box
from streamlit import form
from sympy import root
from core.flags import FlagSet

import yaml
import napari
from napari.qt.threading import thread_worker
from napari.utils.notifications import show_info, show_warning, show_error

from qtpy.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout,
    QPushButton, QLabel, QProgressBar,
    QComboBox, QListWidget, QListWidgetItem,
    QTextEdit, QFileDialog, QLineEdit, QGroupBox, 
    QFormLayout, QSpinBox, QDoubleSpinBox, QCheckBox,
    QStackedWidget, QScrollArea
)


# ---- Deine echten Imports (bitte Pfade ggf. anpassen) ----
from app.run_api import prepare_ctx_from_cfg  
from live_visualization.vis_strategies import build_live_strategies
from live_visualization.live_controller import start_live_pipeline


# -----------------------------
# Cancellation (cooperative)
# -----------------------------
class CancelToken:
    def __init__(self) -> None:
        self._event = threading.Event()

    def cancel(self) -> None:
        self._event.set()

    def is_cancelled(self) -> bool:
        return self._event.is_set()

    def reset(self) -> None:
        self._event.clear()


# -----------------------------
# Pipeline modules -> flags
# -----------------------------
@dataclass(frozen=True)
class PipelineModule:
    name: str
    flags: Dict[str, bool]
    description: str = ""


AVAILABLE_MODULES: List[PipelineModule] = [
    PipelineModule(
        name="Load Data",
        flags={"load_data_tf": True},
        description="Lädt Rohdaten / TIFF-Stacks."
    ),
    PipelineModule(
        name="Segmentation",
        flags={"start_segmentation_tf": True},
        description="Startet Segmentierung (z.B. Cellpose)."
    ),
    PipelineModule(
        name="Build Cells Table",
        flags={"build_cells_tf": True},
        description="Erzeugt Zell-Mapping-Tabelle / Kenngrößen."
    ),
    PipelineModule(
        name="Segment Cluster Masks",
        flags={"build_cluster_mask_tf": True},
        description="Start Segmentierung Cluster."
    ),
    PipelineModule(
        name="Build Cluster Assignment",
        flags={"build_cluster_assignment_tf": True},
        description="Start Segmentierung Cluster."
    ),
    PipelineModule(
        name="Build Lumen",
        flags={"build_lumen_tf": True},
        description="Erzeugt Lumen-Masken."
    ),
    PipelineModule(
        name="Live View",
        flags={"live_view_tf": True},
        description="Aktiviert Live-Refresh / Visualisierung."
    ),
    PipelineModule(
        name="Interactive Viz",
        flags={"interactive_viz_tf": True},
        description="Interaktive Visualisierung in Napari."
    ),
    PipelineModule(
        name="Contact Analysis",
        flags={"contact_analysis_tf": True},
        description="Analyse von Zell-Zell und Zell-ECM/Lumen Kontakten."
    ),
]


def merge_flags(modules: List[PipelineModule]) -> Tuple[Dict[str, bool], List[str]]:
    merged: Dict[str, bool] = {}
    warnings: List[str] = []
    provenance: Dict[str, Tuple[bool, str]] = {}

    for m in modules:
        for k, v in m.flags.items():
            if k in merged and merged[k] != v:
                prev_v, prev_m = provenance[k]
                warnings.append(
                    f'Konflikt bei Flag "{k}": {prev_m} setzte {prev_v}, '
                    f'{m.name} setzt {v} → nehme "{m.name}" (last wins).'
                )
            merged[k] = v
            provenance[k] = (v, m.name)

    return merged, warnings

def get_all_flag_defaults_false() -> Dict[str, bool]:
    """
    Liefert alle Flag-Namen aus dem Pydantic FlagSet als Dict mit default False.
    Kompatibel mit Pydantic v1 und v2.
    """
    # Pydantic v2
    if hasattr(FlagSet, "model_fields"):
        keys = list(FlagSet.model_fields.keys())
    # Pydantic v1
    else:
        keys = list(FlagSet.__fields__.keys())

    return {k: False for k in keys}
# -----------------------------
# GUI Widget
# -----------------------------
class MiniPipelineApp(QWidget):
    def __init__(self, viewer: napari.Viewer):
        super().__init__()
        self.viewer = viewer
        self.cancel_token = CancelToken()
        self.worker = None

        self.selected_modules: List[PipelineModule] = []

        # State: config & dataset
        self.config_path: Optional[Path] = None
        self.dataset_path: Optional[Path] = None
        self.cfg_loaded: Optional[dict] = None

        root = QVBoxLayout(self)

        # --- Status / Progress ---
        self.status = QLabel("Status: Idle")
        root.addWidget(self.status)

        self.progress = QProgressBar()
        self.progress.setRange(0, 100)
        self.progress.setValue(0)
        root.addWidget(self.progress)

        # --- Config / Dataset panel ---
        root.addWidget(QLabel("Config & Dataset"))

        cfg_row = QHBoxLayout()
        self.cfg_line = QLineEdit()
        self.cfg_line.setPlaceholderText("params.yaml (optional)")
        cfg_row.addWidget(self.cfg_line)

        self.btn_browse_cfg = QPushButton("Browse YAML")
        self.btn_browse_cfg.clicked.connect(self.on_browse_cfg)
        cfg_row.addWidget(self.btn_browse_cfg)

        self.btn_load_cfg = QPushButton("Load YAML")
        self.btn_load_cfg.clicked.connect(self.on_load_cfg)
        cfg_row.addWidget(self.btn_load_cfg)

        root.addLayout(cfg_row)

        data_row = QHBoxLayout()
        self.data_line = QLineEdit()
        self.data_line.setPlaceholderText("source_image (TIFF) – auswählen…")
        data_row.addWidget(self.data_line)

        self.btn_browse_data = QPushButton("Browse TIFF")
        self.btn_browse_data.clicked.connect(self.on_browse_dataset)
        data_row.addWidget(self.btn_browse_data)

        root.addLayout(data_row)

        root.addWidget(QLabel("—" * 40))

        # --- Buttons row ---
        row = QHBoxLayout()
        self.btn_start = QPushButton("▶ Start (real pipeline)")
        self.btn_start.clicked.connect(self.on_start_real)
        row.addWidget(self.btn_start)

        self.btn_cancel = QPushButton("⛔ Cancel")
        self.btn_cancel.setEnabled(False)
        self.btn_cancel.clicked.connect(self.on_cancel)
        row.addWidget(self.btn_cancel)

        self.btn_end = QPushButton("■ End (close)")
        self.btn_end.clicked.connect(self.on_end)
        row.addWidget(self.btn_end)

        root.addLayout(row)

        root.addWidget(QLabel("—" * 40))

        # --- Pipeline Builder UI ---
        root.addWidget(QLabel("Pipeline Builder"))

        pick_row = QHBoxLayout()
        self.module_dropdown = QComboBox()
        for m in AVAILABLE_MODULES:
            self.module_dropdown.addItem(m.name)
        pick_row.addWidget(self.module_dropdown)

        self.btn_add = QPushButton("Add")
        self.btn_add.clicked.connect(self.on_add_module)
        pick_row.addWidget(self.btn_add)

        root.addLayout(pick_row)

        self.module_list = QListWidget()
        self.module_list.setMaximumHeight(120)
        root.addWidget(self.module_list)

        list_row = QHBoxLayout()
        self.btn_remove = QPushButton("Remove selected")
        self.btn_remove.clicked.connect(self.on_remove_selected)
        list_row.addWidget(self.btn_remove)

        self.btn_clear = QPushButton("Clear")
        self.btn_clear.clicked.connect(self.on_clear)
        list_row.addWidget(self.btn_clear)

        root.addLayout(list_row)

        root.addWidget(QLabel("Resultierende Flags (True/False):"))
        self.flags_view = QTextEdit()
        self.flags_view.setReadOnly(True)
        self.flags_view.setMinimumHeight(100)
        root.addWidget(self.flags_view)

        self._refresh_flags_view()

        # --- Segmentation ---
        root.addWidget(QLabel("—" * 40))
        root.addWidget(QLabel("Segmentation Config"))

        self.btn_add_seg = QPushButton("Add Segmentation")
        self.btn_add_seg.clicked.connect(self.on_add_segmentation)
        root.addWidget(self.btn_add_seg)

        # Scroll area, damit viele Strukturen reinpassen
        self.seg_scroll = QScrollArea()
        self.seg_scroll.setWidgetResizable(True)

        self.seg_container = QWidget()
        self.seg_layout = QVBoxLayout(self.seg_container)
        self.seg_layout.setContentsMargins(0, 0, 0, 0)
        self.seg_layout.setSpacing(8)

        self.seg_scroll.setWidget(self.seg_container)
        root.addWidget(self.seg_scroll)

        self.seg_entries: List[SegmentationEntryWidget] = []

        # --- LayOut Spezifikationen ---
        self.module_list.setMaximumHeight(120)
        
        self.flags_view.setMaximumHeight(160)
        self.flags_view.setMinimumHeight(140)

    # -------------------------
    # UI helpers
    # -------------------------
    def _set_running_ui(self, running: bool) -> None:
        self.btn_start.setEnabled(not running)
        self.btn_cancel.setEnabled(running)

        # während run: UI einfrieren (einfach & robust)
        self.btn_add.setEnabled(not running)
        self.btn_remove.setEnabled(not running)
        self.btn_clear.setEnabled(not running)
        self.module_dropdown.setEnabled(not running)
        self.module_list.setEnabled(not running)

        self.btn_browse_cfg.setEnabled(not running)
        self.btn_load_cfg.setEnabled(not running)
        self.btn_browse_data.setEnabled(not running)
        self.cfg_line.setEnabled(not running)
        self.data_line.setEnabled(not running)
 
    def _refresh_flags_view(self) -> None:
        merged, warns = merge_flags(self.selected_modules)

        # 1) alle Flags anzeigen: default False
        all_flags = get_all_flag_defaults_false()

        # 2) defaults aus dem FlagSet übernehmen (optional aber sinnvoll!)
        #    damit du z.B. show_raw_tf=True auch ohne Module siehst
        try:
            defaults = FlagSet().dict() if hasattr(FlagSet(), "dict") else FlagSet().model_dump()
            all_flags.update(defaults)
        except Exception:
            pass
        # 3) Modul-Auswahl überschreibt (last wins)
        all_flags.update(merged)

        flags_sorted = {k: all_flags[k] for k in sorted(all_flags.keys())}
        text = json.dumps(flags_sorted, indent=2, ensure_ascii=False)
        if warns:
            text += "\n\n# WARNUNGEN\n" + "\n".join(f"- {w}" for w in warns)

        self.flags_view.setPlainText(text)

        if warns:
            show_warning(warns[-1])

    def _find_module_by_name(self, name: str) -> PipelineModule:
        for m in AVAILABLE_MODULES:
            if m.name == name:
                return m
        raise KeyError(name)

    def _set_modules_from_flags(self, flags_dict: Dict[str, bool]) -> None:
        """
        Very simple mapping: wenn ein Modul-Flagset vollständig in flags_dict True ist,
        wird das Modul hinzugefügt.
        """
        self.module_list.clear()
        self.selected_modules.clear()

        for m in AVAILABLE_MODULES:
            ok = True
            for k, v in m.flags.items():
                if flags_dict.get(k) != v:
                    ok = False
                    break
            if ok:
                self.selected_modules.append(m)
                item = QListWidgetItem(m.name)
                if m.description:
                    item.setToolTip(m.description)
                self.module_list.addItem(item)

        self._refresh_flags_view()

    # -------------------------
    # Config/Dataset actions
    # -------------------------
    def on_browse_cfg(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "Select params.yaml", "", "YAML (*.yml *.yaml)")
        if path:
            self.cfg_line.setText(path)
            self.config_path = Path(path)

    def on_load_cfg(self) -> None:
        # YAML laden und UI vorbefüllen
        p_txt = self.cfg_line.text().strip()
        if not p_txt:
            show_warning("Kein YAML-Pfad angegeben.")
            return

        p = Path(p_txt).expanduser().resolve()
        if not p.exists():
            show_error(f"Config not found: {p}")
            return

        try:
            with open(p, "r") as f:
                cfg = yaml.safe_load(f) or {}
        except Exception as e:
            show_error(f"Failed to read YAML: {e}")
            return

        self.config_path = p
        self.cfg_loaded = cfg

        # source_image vorbefüllen, falls vorhanden
        src = cfg.get("source_image")
        if src:
            self.dataset_path = Path(src)
            self.data_line.setText(str(src))

        # Flags in Builder vorbefüllen
        flags_dict = cfg.get("flags", {}) or {}
        if isinstance(flags_dict, dict):
            self._set_modules_from_flags(flags_dict)

        # Segmentation UI vorbefüllen
        seg_cfg = cfg.get("segmentation", []) or []
        # alte UI-Einträge entfernen
        for w in list(self.seg_entries):
            self._remove_segmentation_entry(w)

        for seg in seg_cfg:
            w = SegmentationEntryWidget(on_remove=self._remove_segmentation_entry)
            w.from_dict(seg)          # musst du hinzufügen (siehe unten)
            self.seg_entries.append(w)
            self.seg_layout.addWidget(w)

        show_info("YAML loaded and UI prefilled.")


    def on_browse_dataset(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "Select source_image", "", "TIFF (*.tif *.tiff)")
        if path:
            self.data_line.setText(path)
            self.dataset_path = Path(path).expanduser().resolve()

    # -------------------------
    # Pipeline builder actions
    # -------------------------
    def on_add_module(self) -> None:
        name = self.module_dropdown.currentText()
        m = self._find_module_by_name(name)

        self.selected_modules.append(m)
        item = QListWidgetItem(m.name)
        if m.description:
            item.setToolTip(m.description)
        self.module_list.addItem(item)

        self._refresh_flags_view()

    def on_remove_selected(self) -> None:
        row = self.module_list.currentRow()
        if row < 0:
            return
        self.module_list.takeItem(row)
        del self.selected_modules[row]
        self._refresh_flags_view()

    def on_clear(self) -> None:
        self.module_list.clear()
        self.selected_modules.clear()
        self._refresh_flags_view()

    # -------------------------
    # Segmentation actions
    # -------------------------
    def on_add_segmentation(self) -> None:
        w = SegmentationEntryWidget(on_remove=self._remove_segmentation_entry)
        self.seg_entries.append(w)
        self.seg_layout.addWidget(w)

    def _remove_segmentation_entry(self, w: SegmentationEntryWidget) -> None:
        if w in self.seg_entries:
            self.seg_entries.remove(w)
        w.setParent(None)
        w.deleteLater()

    # -------------------------
    # Run / Cancel / End
    # -------------------------
    def on_start_real(self) -> None:
        """
        Startet die *echte* Pipeline via prepare_ctx_from_cfg + start_live_pipeline(viewer=self.viewer).
        Wichtig: start_live_pipeline muss intern compute im Hintergrund machen; UI bleibt im Mainthread.
        """
        self.cancel_token.reset()
        self.status.setText("Status: Starting…")
        self.progress.setValue(0)

        # flags aus builder
        flags_dict, warns = merge_flags(self.selected_modules)

        # In Napari-Kontext macht "live_view_tf" praktisch immer Sinn:
        # (du kannst das später wieder optional machen)
        flags_dict["live_view_tf"] = True

        # dataset
        src_txt = self.data_line.text().strip()
        if not src_txt:
            show_warning("Bitte zuerst ein TIFF als source_image auswählen.")
            return

        self.dataset_path = Path(src_txt).expanduser().resolve()
        if not self.dataset_path.exists():
            show_error(f"Dataset not found: {self.dataset_path}")
            return

        # cfg Basis: YAML, falls geladen, sonst Minimal-CFG
        cfg = dict(self.cfg_loaded) if isinstance(self.cfg_loaded, dict) else {}
        cfg.setdefault("workdir", "runs/demo")
        cfg["source_image"] = str(self.dataset_path)
        cfg["flags"] = {**(cfg.get("flags", {}) or {}), **flags_dict}
        cfg["segmentation"] = [e.to_dict() for e in self.seg_entries]
        print("cfg for run:", json.dumps(cfg, indent=2))
        bad = [d for d in cfg["segmentation"] if not d.get("name")]
        if bad:
            show_warning("Mindestens eine Segmentation-Struktur hat keinen Namen.")
        
        # config_path: wenn kein YAML gewählt wurde, setze Dummy (für Registry)
        config_path = self.config_path or Path("config/params.yaml")

        try:
            ctx, flags = prepare_ctx_from_cfg(cfg, config_path)
        except Exception as e:
            show_error(f"prepare_ctx_from_cfg failed: {e}")
            return

        # UI state
        self._set_running_ui(True)
        self.status.setText("Status: Running (live)…")
        show_info("Starting live pipeline…")

        try:
            strategies = build_live_strategies(flags)
            # >>> Mainthread: viewer existiert bereits, NICHT neu erzeugen! <<<
            start_live_pipeline(ctx, flags, strategies, viewer=self.viewer)
        except Exception as e:
            self._set_running_ui(False)
            self.status.setText("Status: Failed")
            tb = traceback.format_exc()
            show_error("start_live_pipeline failed:\n" + tb)
            return

        # Hinweis: Progress/Cancel hooken wir als nächstes an deine Pipeline (ctx.cancel_requested etc.)
        self.status.setText("Status: Live pipeline started.")
        # Start-Button deaktiviert lassen? Fürs Erste: wieder aktivieren, sobald du Run-Lifecycle sauber trackst.
        # In vielen Setups bleibt Start deaktiviert, bis Worker finished.
        self._set_running_ui(False)

    def on_cancel(self) -> None:
        # Hier brauchst du als nächstes ein kooperatives Cancel in deiner echten Pipeline:
        # z.B. ctx.cancel_requested = True und Steps checken das.
        self.cancel_token.cancel()
        self.status.setText("Status: Cancel requested…")
        show_warning("Cancel requested. (Implementiere ctx.cancel_requested Checks in den Pipeline-Steps.)")

    def on_end(self) -> None:
        if self.btn_cancel.isEnabled():
            show_warning("Run läuft noch. Cancel wäre sauberer als sofort zu schließen.")
        self.viewer.window.close()

class SegmentationEntryWidget(QWidget):
    """
    Ein Eintrag entspricht einem Element in cfg["segmentation"] (wie in params.yaml).
    """
    def __init__(self, on_remove=None):
        super().__init__()
        self.on_remove = on_remove

        root = QVBoxLayout(self)

        # Header row: name + remove
        header = QHBoxLayout()
        self.name_edit = QLineEdit()
        self.name_edit.setPlaceholderText("Structure name (e.g., cytoplasm, nuclei, DSG2)")
        header.addWidget(QLabel("Name:"))
        header.addWidget(self.name_edit)

        self.btn_remove = QPushButton("Remove")
        self.btn_remove.clicked.connect(self._remove_self)
        header.addWidget(self.btn_remove)
        root.addLayout(header)

        # Method dropdown
        method_row = QHBoxLayout()
        self.method_combo = QComboBox()
        self.method_combo.addItems(["cellpose", "threshold", "blob"])
        self.method_combo.currentTextChanged.connect(self._on_method_changed)
        method_row.addWidget(QLabel("Method:"))
        method_row.addWidget(self.method_combo)
        root.addLayout(method_row)

        # Stacked params (cellpose vs threshold)
        self.stack = QStackedWidget()
        self.cellpose_panel = self._build_cellpose_panel()
        self.threshold_panel = self._build_threshold_panel()
        self.blob_panel = self._build_blob_panel()

        self.stack.addWidget(self.cellpose_panel)
        self.stack.addWidget(self.threshold_panel)
        self.stack.addWidget(self.blob_panel)

        root.addWidget(self.stack)

        # default
        self._on_method_changed(self.method_combo.currentText())

    def _remove_self(self):
        if self.on_remove is not None:
            self.on_remove(self)

    def _on_method_changed(self, method: str):
        if method == "cellpose":
            self.stack.setCurrentWidget(self.cellpose_panel)
        elif method == "threshold":
            self.stack.setCurrentWidget(self.threshold_panel)
        elif method == "blob":
            self.stack.setCurrentWidget(self.blob_panel)
        else:
            self.stack.setCurrentWidget(self.cellpose_panel)

    def from_dict(self, d: dict) -> None:
        self.name_edit.setText(str(d.get("name", "") or ""))

        method = d.get("method", "cellpose")
        if method not in ("cellpose", "threshold", "blob"):
            method = "cellpose"
        self.method_combo.setCurrentText(method)

        if method == "cellpose":
            self.cp_model_type.setText(str(d.get("model_type", "cpsam")))
            self.cp_channels.setText(json.dumps(d.get("channels", [1, 0])))
            self.cp_do_3d.setChecked(bool(d.get("do_3D", True)))
    
            diam = d.get("diameter", 120)
            if diam is None:
                diam = 0  # None/null in YAML -> Auto
            self.cp_diameter.setValue(int(diam))

            self.cp_flow_threshold.setValue(float(d.get("flow_threshold", 0.0)))
            self.cp_cellprob_threshold.setValue(float(d.get("cellprob_threshold", -4.0)))
            self.cp_normalize.setChecked(bool(d.get("normalize", True)))
            self.cp_niter.setValue(int(d.get("niter", 4000)))
            self.cp_min_size.setValue(int(d.get("min_size", 0)))

        elif method == "threshold":
            self.th_channels.setValue(int(d.get("channels", 1)))
            self.th_rel_low.setValue(float(d.get("relative_low", 0.2)))
            self.th_rel_high.setValue(float(d.get("relative_high", 0.9)))

        elif method == "blob":
            self.blob_channels.setValue(int(d.get("channels", 0)))
            self.blob_min_sigma.setValue(float(d.get("min_sigma", 1.5)))
            self.blob_max_sigma.setValue(float(d.get("max_sigma", 4.0)))
            self.blob_num_sigma.setValue(int(d.get("num_sigma", 8)))
            self.blob_threshold.setValue(float(d.get("threshold", 0.03)))
            self.blob_overlap.setValue(float(d.get("overlap", 0.5)))
            self.blob_min_radius.setValue(float(d.get("min_blob_radius", 1.5)))

            max_blob_radius = d.get("max_blob_radius", 8.0)
            if max_blob_radius is None:
                max_blob_radius = 0.0
            self.blob_max_radius.setValue(float(max_blob_radius))

            self.blob_min_size.setValue(int(d.get("min_size", 5)))
            self.blob_background_subtraction.setChecked(bool(d.get("background_subtraction", True)))
            self.blob_background_sigma.setValue(float(d.get("background_sigma", 8.0)))
            self.blob_smoothing.setChecked(bool(d.get("smoothing", True)))
            self.blob_smoothing_sigma.setValue(float(d.get("smoothing_sigma", 0.8)))
            self.blob_exclude_border.setChecked(bool(d.get("exclude_border", False)))

    # ---------- Panels ----------
    def _build_cellpose_panel(self) -> QWidget:
        box = QGroupBox("Cellpose parameters")
        form = QFormLayout(box)

        self.cp_model_type = QLineEdit("cpsam")
        form.addRow("model_type", self.cp_model_type)

        self.cp_channels = QLineEdit("[1,0]")
        self.cp_channels.setToolTip("Example: [1,0] or [0] (will be parsed)")
        form.addRow("channels", self.cp_channels)

        self.cp_do_3d = QCheckBox()
        self.cp_do_3d.setChecked(True)
        form.addRow("do_3D", self.cp_do_3d)

        # Main params
        self.cp_diameter = QSpinBox()
        self.cp_diameter.setRange(0, 5000)
        self.cp_diameter.setValue(120)
        form.addRow("diameter (px)", self.cp_diameter)

        self.cp_flow_threshold = QDoubleSpinBox()
        self.cp_flow_threshold.setRange(-100.0, 100.0)
        self.cp_flow_threshold.setDecimals(3)
        self.cp_flow_threshold.setValue(0.0)
        form.addRow("flow_threshold", self.cp_flow_threshold)

        self.cp_cellprob_threshold = QDoubleSpinBox()
        self.cp_cellprob_threshold.setRange(-100.0, 100.0)
        self.cp_cellprob_threshold.setDecimals(3)
        self.cp_cellprob_threshold.setValue(-4.0)
        form.addRow("cellprob_threshold", self.cp_cellprob_threshold)

        self.cp_normalize = QCheckBox()
        self.cp_normalize.setChecked(True)
        form.addRow("normalize", self.cp_normalize)

        self.cp_niter = QSpinBox()
        self.cp_niter.setRange(1, 20000)
        self.cp_niter.setValue(4000)
        form.addRow("niter", self.cp_niter)

        self.cp_min_size = QSpinBox()
        self.cp_min_size.setRange(0, 100000)
        self.cp_min_size.setValue(0)
        form.addRow("min_size", self.cp_min_size)

        return box

    def _build_threshold_panel(self) -> QWidget:
        box = QGroupBox("Threshold parameters")
        form = QFormLayout(box)

        self.th_channels = QSpinBox()
        self.th_channels.setRange(0, 100)
        self.th_channels.setValue(1)
        form.addRow("channels", self.th_channels)

        self.th_rel_low = QDoubleSpinBox()
        self.th_rel_low.setRange(0.0, 1.0)
        self.th_rel_low.setDecimals(3)
        self.th_rel_low.setValue(0.2)
        form.addRow("relative_low", self.th_rel_low)

        self.th_rel_high = QDoubleSpinBox()
        self.th_rel_high.setRange(0.0, 1.0)
        self.th_rel_high.setDecimals(3)
        self.th_rel_high.setValue(0.9)
        form.addRow("relative_high", self.th_rel_high)

        return box

    def _build_blob_panel(self) -> QWidget:
        box = QGroupBox("Blob detection parameters")
        form = QFormLayout(box)

        # Kanal
        self.blob_channels = QSpinBox()
        self.blob_channels.setRange(0, 100)
        self.blob_channels.setValue(0)
        form.addRow("channels", self.blob_channels)

        # Sigma-Range
        self.blob_min_sigma = QDoubleSpinBox()
        self.blob_min_sigma.setRange(0.1, 100.0)
        self.blob_min_sigma.setDecimals(2)
        self.blob_min_sigma.setValue(1.5)
        form.addRow("min_sigma", self.blob_min_sigma)

        self.blob_max_sigma = QDoubleSpinBox()
        self.blob_max_sigma.setRange(0.1, 100.0)
        self.blob_max_sigma.setDecimals(2)
        self.blob_max_sigma.setValue(4.0)
        form.addRow("max_sigma", self.blob_max_sigma)

        self.blob_num_sigma = QSpinBox()
        self.blob_num_sigma.setRange(1, 100)
        self.blob_num_sigma.setValue(8)
        form.addRow("num_sigma", self.blob_num_sigma)

        # Blob-Detektionsschwelle
        self.blob_threshold = QDoubleSpinBox()
        self.blob_threshold.setRange(0.000, 10.0)
        self.blob_threshold.setDecimals(4)
        self.blob_threshold.setSingleStep(0.005)
        self.blob_threshold.setValue(0.03)
        form.addRow("threshold", self.blob_threshold)

        self.blob_overlap = QDoubleSpinBox()
        self.blob_overlap.setRange(0.0, 1.0)
        self.blob_overlap.setDecimals(3)
        self.blob_overlap.setSingleStep(0.05)
        self.blob_overlap.setValue(0.5)
        form.addRow("overlap", self.blob_overlap)

        # Größenfilter
        self.blob_min_radius = QDoubleSpinBox()
        self.blob_min_radius.setRange(0.0, 100.0)
        self.blob_min_radius.setDecimals(2)
        self.blob_min_radius.setValue(1.5)
        form.addRow("min_blob_radius", self.blob_min_radius)

        self.blob_max_radius = QDoubleSpinBox()
        self.blob_max_radius.setRange(0.0, 100.0)
        self.blob_max_radius.setDecimals(2)
        self.blob_max_radius.setValue(8.0)
        form.addRow("max_blob_radius", self.blob_max_radius)

        self.blob_min_size = QSpinBox()
        self.blob_min_size.setRange(0, 100000)
        self.blob_min_size.setValue(5)
        form.addRow("min_size", self.blob_min_size)

        # optionale Vorverarbeitung
        self.blob_background_subtraction = QCheckBox()
        self.blob_background_subtraction.setChecked(True)
        form.addRow("background_subtraction", self.blob_background_subtraction)

        self.blob_background_sigma = QDoubleSpinBox()
        self.blob_background_sigma.setRange(0.1, 100.0)
        self.blob_background_sigma.setDecimals(2)
        self.blob_background_sigma.setValue(8.0)
        form.addRow("background_sigma", self.blob_background_sigma)

        self.blob_smoothing = QCheckBox()
        self.blob_smoothing.setChecked(True)
        form.addRow("smoothing", self.blob_smoothing)

        self.blob_smoothing_sigma = QDoubleSpinBox()
        self.blob_smoothing_sigma.setRange(0.1, 20.0)
        self.blob_smoothing_sigma.setDecimals(2)
        self.blob_smoothing_sigma.setValue(0.8)
        form.addRow("smoothing_sigma", self.blob_smoothing_sigma)

        # Randbehandlung
        self.blob_exclude_border = QCheckBox()
        self.blob_exclude_border.setChecked(False)
        form.addRow("exclude_border", self.blob_exclude_border)

        return box

    # ---------- Serialization ----------
    def to_dict(self) -> dict:
        name = self.name_edit.text().strip()
        method = self.method_combo.currentText()

        if not name:
            # bewusst leer lassen oder placeholder? Ich würde hier später validieren.
            name = ""

        if method == "cellpose":
            return {
                "name": name,
                "method": "cellpose",
                "model_type": self.cp_model_type.text().strip(),
                "channels": self._parse_channels(self.cp_channels.text().strip()),
                "do_3D": bool(self.cp_do_3d.isChecked()),
                "diameter": int(self.cp_diameter.value()),
                "flow_threshold": float(self.cp_flow_threshold.value()),
                "cellprob_threshold": float(self.cp_cellprob_threshold.value()),
                "normalize": bool(self.cp_normalize.isChecked()),
                "niter": int(self.cp_niter.value()),
                "min_size": int(self.cp_min_size.value()),
            }

        # threshold
        return {
            "name": name,
            "method": "threshold",
            "channels": int(self.th_channels.value()),
            "relative_low": float(self.th_rel_low.value()),
            "relative_high": float(self.th_rel_high.value()),
        }

    def _parse_channels(self, txt: str):
        """
        Erwartet z.B. '[1,0]' oder '[0]'. Fallback: string.
        """
        try:
            obj = json.loads(txt)
            return obj
        except Exception:
            # fallback: user hat evtl. '1,0' oder '0' eingetragen
            # -> minimal robust machen
            t = txt.strip().strip("[]")
            if not t:
                return []
            parts = [p.strip() for p in t.split(",")]
            out = []
            for p in parts:
                if p == "":
                    continue
                out.append(int(p))
            return out


def main() -> None:
    viewer = napari.Viewer()
    viewer.window.add_dock_widget(MiniPipelineApp(viewer), area="right")
    napari.run()


if __name__ == "__main__":
    main()
