# live_visualization/live_controller.py

from __future__ import annotations

from typing import Optional
import napari
from napari.qt.threading import thread_worker
from qtpy.QtCore import QTimer

from live_visualization.live_vis_pipeline import VisualizerPipeline


def start_live_pipeline(ctx, flags, strategies, viewer: Optional[napari.Viewer] = None):
    """
    Startet Live-Visualisierung:

    - UI (Viewer + Timer + Layer Updates) läuft im Main-Thread.
    - Pipeline läuft im Hintergrund (Worker).
    - Wenn viewer None ist: erstellt einen neuen Viewer und startet napari.run()
      (Standalone/CLI).
    - Wenn viewer übergeben ist: nutzt den existierenden Viewer (Napari-Plugin/Widget),
      und startet KEINEN zweiten Eventloop.

    Returns:
        viewer, worker, timer
    """

    # --- 0) Mehrfachstart verhindern (optional, aber sehr hilfreich) ---
    
    if getattr(ctx, "_live_running", False):
        ctx.logger.warning("[LIVE] Live-Pipeline läuft bereits – ignoriere erneuten Start.")
        return getattr(ctx, "_live_viewer", viewer), getattr(ctx, "_live_worker", None), getattr(ctx, "_live_timer", None)

    ctx._live_running = True

    # --- 1) Viewer im Main-Thread: entweder übernehmen oder erstellen ---
    created_viewer = False
    if viewer is None:
        viewer = napari.Viewer()
        created_viewer = True

    # Merke viewer im ctx (wichtig für Lifetime)
    ctx._live_viewer = viewer

    vis_pipeline = VisualizerPipeline(strategies)
    ctx._vis_pipeline = vis_pipeline

    # Dirty-Flag Logik
    ctx.needs_refresh = True  # initial einmal zeichnen (hilft beim Debug)

    # --- 2) Callback nach jedem Step ---
    def on_step_finished(step, ctx_):
        # Logging + Meta
        if hasattr(ctx_, "logger"):
            ctx_.logger.info(f"[LIVE] Step abgeschlossen: {step.name}")
        ctx_.last_step_name = step.name

        # Signal an UI: bitte aktualisieren
        ctx_.needs_refresh = True

    # --- 3) Worker für die Pipeline (Background) ---
    # Lazy import, damit UI auch ohne schwere deps starten kann
    from pipeline.orchestrator import run_pipeline

    @thread_worker(connect={
        "returned": lambda _: _on_pipeline_done(ctx),
        "errored": lambda e: _on_pipeline_error(ctx, e),
    })
    def pipeline_worker():
        # Wichtig: run_pipeline darf KEINE direkten viewer/layer updates machen
        run_pipeline(ctx, flags, on_step_finished=on_step_finished)
        return "done"

    worker = pipeline_worker()
    ctx._live_worker = worker

    # --- 4) Timer im GUI-Thread: aktualisiert Viewer wenn needs_refresh ---
    def periodic_refresh():
        if getattr(ctx, "needs_refresh", False):
            ctx.needs_refresh = False
            try:
                if hasattr(ctx, "logger"):
                    ctx.logger.info("[LIVE] Aktualisiere Viewer-Layer …")
                vis_pipeline.update_viewer(viewer, ctx)
            except Exception as e:
                # UI soll nicht sterben, wenn ein Update crasht
                if hasattr(ctx, "logger"):
                    ctx.logger.exception(f"[LIVE] update_viewer failed: {e}")
                else:
                    print("[LIVE] update_viewer failed:", e)

    # Parent setzen, damit QTimer nicht GC'd wird
    timer = QTimer(viewer.window._qt_window)
    timer.setInterval(100)  # 0.3s: "live" genug; später adaptiv
    timer.timeout.connect(periodic_refresh)
    timer.start()
    ctx.logger.info("[LIVE] timer started")
    
    ctx._live_timer = timer

    # --- 5) Worker starten ---
    ctx.logger.info("[LIVE] starting worker now")
    #worker.start()

    # --- 6) Nur im Standalone-Fall den Eventloop starten ---
    if created_viewer:
        napari.run()

    return viewer, worker, timer


def _on_pipeline_done(ctx):
    ctx._live_running = False
    if hasattr(ctx, "logger"):
        ctx.logger.info("[LIVE] Pipeline beendet.")
    ctx.needs_refresh = True  # final refresh


def _on_pipeline_error(ctx, exc: BaseException):
    ctx._live_running = False
    if hasattr(ctx, "logger"):
        ctx.logger.exception(f"[LIVE] Pipeline crashed: {exc}")
    else:
        print("[LIVE] Pipeline crashed:", exc)
    ctx.needs_refresh = True
