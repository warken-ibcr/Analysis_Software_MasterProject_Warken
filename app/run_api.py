# app/run_api.py
import yaml
from pathlib import Path
from core.flags import FlagSet
from core.context import RunContext
from core.registry import PathRegistry, Keys
from pipeline.orchestrator import run_pipeline
from live_visualization.vis_strategies import build_live_strategies
from live_visualization.live_controller import start_live_pipeline


def load_cfg(config_path: Path) -> dict:
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


def prepare_ctx_from_cfg(cfg: dict, config_path: Path) -> tuple[RunContext, FlagSet]:
    flags = FlagSet(**cfg.get("flags", {}))
    workdir = Path(cfg.get("workdir", "runs/demo"))

    reg = PathRegistry()
    ctx = RunContext(workdir=workdir, registry=reg, config=cfg)

    reg.put(Keys.CONFIG, str(config_path))

    if src := cfg.get("source_image"):
        reg.put(Keys.SOURCE_IMAGE, src)
        reg.put(Keys.BASE_NAME, Path(src).stem)

    return ctx, flags


def run_with_viewer(ctx: RunContext, flags: FlagSet, viewer):
    strategies = build_live_strategies(flags)
    # WICHTIG: viewer reinreichen, nicht neu erzeugen!
    start_live_pipeline(ctx, flags, strategies, viewer=viewer)


def run_headless(ctx: RunContext, flags: FlagSet):
    run_pipeline(ctx, flags)
