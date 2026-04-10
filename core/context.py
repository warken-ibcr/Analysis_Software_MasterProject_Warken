from dataclasses import dataclass
from pathlib import Path
import tifffile as tiff
from .logging import init_logger
from .registry import PathRegistry


@dataclass
class RunContext:
    workdir: Path
    registry: PathRegistry
    config: dict


    def __post_init__(self):
        self.workdir = Path(self.workdir)
        self.workdir.mkdir(parents=True, exist_ok=True)
        self.logger = init_logger()


    def save_array(self, arr, filename: str) -> str:
        p = self.workdir / filename
        p.parent.mkdir(parents=True, exist_ok=True)
        tiff.imwrite(str(p), arr)
        return str(p)