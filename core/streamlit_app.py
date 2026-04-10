import streamlit as st
import threading
import time

# Falls du deine Pipeline aus einem Modul importieren möchtest:
# from pipeline.orchestrator import run_pipeline
# from core.context import RunContext
# from core.flags import FlagSet

st.set_page_config(page_title="CellProject Frontend", layout="centered")

st.title("🧬 CellProject – Pipeline Control")

# Platz für Log-Ausgabe
log_placeholder = st.empty()


def pipeline_worker():
    """Dummy-Pipeline oder echte Pipeline hier starten."""
    # Beispiel: Live-Logausgabe
    for i in range(10):
        log_placeholder.write(f"🔄 Pipeline Schritt {i+1}/10 läuft ...")
        time.sleep(0.5)

    log_placeholder.success("✅ Pipeline erfolgreich abgeschlossen!")


# UI-Button
if st.button("🚀 Pipeline starten"):
    log_placeholder.write("⏳ Starte Pipeline...")

    # Pipeline in separatem Thread starten
    thread = threading.Thread(target=pipeline_worker)
    thread.start()
