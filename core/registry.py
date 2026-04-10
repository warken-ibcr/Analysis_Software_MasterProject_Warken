# core/registry.py
from enum import Enum

try:
    # Python ≥ 3.11
    from enum import StrEnum  # type: ignore[attr-defined]
except ImportError:
    # Fallback für Python < 3.11
    class StrEnum(str, Enum):
        """Backport: StrEnum kompatibel für ältere Python-Versionen."""
        pass


class Keys(StrEnum):
    CONFIG                      = "config"
    SOURCE_IMAGE                = "source_image"
    PREVIEW_IMAGE               = "preview_image"
    METADATA                    = "metadata"  
    BASE_NAME                   = "base_name"
    NORM_IMAGE                  = "norm_image"
    RESTORED_IMAGE              = "restored_image"
    MASK_DATA                   = "mask_data"
    MASK_DIRS                   = "mask_dirs"
    FLOW_DIRS                   = "flow_dirs"
    CELL_TABLE                  = "cells_table"
    ERROR_LOG                   = "error_log"
    CLUSTER_LABELS              = "cluster_labels"
    CLUSTER_MASK_PATH           = "cluster_mask_path"
    RELABELED_MASK_DIRS         = "relabeled_mask_dirs"
    CLUSTER_TABLE               = "cluster_table"
    PATCHED_CELL_TABLE          = "patched_cell_table"
    LUMEN_MASK_PATH             = "lumen_mask_path"
    WATERSHED_CLUSTER_LABELS    = "watershed_cluster_labels"
    COMBINED_MASK_PATH          = "combined_mask_path"
    REFINED_LUMEN_MASK_PATH     = "refined_lumen_mask_path"
    REFINED_COMBINED_MASK_PATH  = "refined_combined_mask_path"
    ADJ_MATRIX_PATH             = "adjacency_matrix_path"
    REFINED_CLUSTER_MASK_PATH   = "refined_cluster_mask_path"
    RELABELED_NUCLEI_MASK_PATH  = "relabeled_nuclei_mask_path"
    


class PathRegistry:
    """Sehr einfache Registry (Dateipfade per Key)."""
    def __init__(self):
        self._store = {}

    def put(self, key: str, path: str):
        self._store[key] = path

    def latest(self, key: str) -> str | None:
        return self._store.get(key)

    def available_keys(self):
        return list(self._store.keys())
