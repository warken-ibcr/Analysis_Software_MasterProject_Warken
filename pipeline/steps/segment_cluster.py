import os
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Tuple, Optional

import numpy as np
import tifffile as tiff
from scipy import ndimage as ndi
from scipy.spatial import cKDTree
from skimage.filters import median
from skimage.morphology import ball
from skimage.segmentation import watershed
from skimage.measure import regionprops

from core.context import RunContext
from core.registry import Keys
from core.context import RunContext


# ======================================================================
# Core-Funktion: Watershed-Clustering auf Basis der Cytoplasma-Maske
# ======================================================================

def segment_clusters_from_cytoplasm_watershed(
    cytoplasm_labels_3d: np.ndarray,
    filter_type: str = "None",
    filter_radius: int = 5,
    min_distance: int = 10,
    min_cluster_size: int = 40,
    logger=None,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Führt Watershed-Clustering auf Basis einer Cytoplasma-Labelmaske durch.

    Schritte:
    - Binärmaske aus cytoplasm_labels_3d > 0
    - optionales Glätten (median / mean)
    - Distance-Transform
    - local_maxima im Distance-Volume
    - cKDTree-basiertes min_distance-Filtering der Seeds
    - Watershed auf -Distance mit Maske
    - Entfernen kleiner Cluster (min_cluster_size)

    Parameters
    ----------
    cytoplasm_labels_3d : np.ndarray
        3D-Labelbild (Z, Y, X), 0=Hintergrund, >0=Zelllabels.
    filter_type : {"median", "mean", None}
        Optionales Pre-Filtering der Binärmaske.
    filter_radius : int
        Radius für Glättungsfilter.
    min_distance : int
        Mindestabstand zwischen Seeds (Voxel).
    min_cluster_size : int
        minimale Voxelanzahl für einen Cluster. Kleinere werden entfernt.

    Returns
    -------
    cluster_labels_3d : np.ndarray
        3D-Labelbild mit Cluster-IDs (0=Hintergrund).
    binary_mask : np.ndarray
        3D-Binärmaske (0/1), die dem verwendeten Cytoplasma-Volumen entspricht.
    """
    if logger:
        logger.info(
            f"[ClusterWatershed] Starte Clustering: "
            f"filter_type={filter_type}, filter_radius={filter_radius}, "
            f"min_distance={min_distance}, min_cluster_size={min_cluster_size}"
        )

    # === Binärmaske ===
    binary_mask = (cytoplasm_labels_3d > 0).astype(np.uint8)

    # === Optionales Filtern ===
    if filter_type == "median":
        selem = ball(filter_radius)
        binary_mask = median(binary_mask, selem)
    elif filter_type == "mean":
        kernel = np.ones((2 * filter_radius + 1,) * 3, dtype=float)
        kernel /= kernel.size
        binary_mask = (
            ndi.convolve(binary_mask.astype(float), kernel) > 0.5
        ).astype(np.uint8)
    elif filter_type is None:
        pass
    else:
        if logger:
            logger.warning(f"[ClusterWatershed] Unbekannter filter_type={filter_type}, ignoriere Filter.")

    # === Distance Transform ===
    distance = ndi.distance_transform_edt(binary_mask)
    logger.info(f"[ClusterWatershed] Max Distance: {distance.max():.2f}")
    # === Seeds via local_maxima ===
    from skimage.morphology import local_maxima

    local_max = local_maxima(distance)
    coords = np.argwhere(local_max)

    # === min_distance Filter mit cKDTree ===
    if len(coords) > 0 and min_distance > 1:
        tree = cKDTree(coords)
        keep = np.ones(len(coords), dtype=bool)
        for i, pt in enumerate(coords):
            if not keep[i]:
                continue
            idx = tree.query_ball_point(pt, r=min_distance)
            # sich selbst entfernen
            if i in idx:
                idx.remove(i)
            keep[idx] = False
        coords = coords[keep]

    if logger:
        logger.info(f"[ClusterWatershed] Seeds nach min_distance-Filter: {len(coords)}")

    # === Marker erstellen ===
    markers = np.zeros_like(binary_mask, dtype=int)
    for i, (z, y, x) in enumerate(coords, start=1):
        markers[z, y, x] = i

    # === Watershed ===
    cluster_labels_3d = watershed(-distance, markers, mask=binary_mask)

    # === Kleine Cluster rausfiltern ===
    if min_cluster_size > 0:
        props = regionprops(cluster_labels_3d.astype(np.int32))
        remove_ids = [p.label for p in props if p.area < min_cluster_size]
        if remove_ids:
            mask_small = np.isin(cluster_labels_3d, remove_ids)
            cluster_labels_3d[mask_small] = 0
            # Re-Label, damit IDs wieder durchgehend sind
            cluster_labels_3d, _ = ndi.label(cluster_labels_3d > 0)

    n_clusters = int(cluster_labels_3d.max()) if cluster_labels_3d.size > 0 else 0
    if logger:
        logger.info(
            f"[ClusterWatershed] Clustering abgeschlossen -> {n_clusters} Cluster "
            f"(min_size={min_cluster_size}, min_distance={min_distance}, filter={filter_type})"
        )
    else:
        print(
            f"[DEBUG] Clustering abgeschlossen → {n_clusters} Cluster "
            f"(min_size={min_cluster_size}, min_distance={min_distance}, filter={filter_type})"
        )

    return cluster_labels_3d, binary_mask


# ======================================================================
# Pipeline-Step als dataclass
# ======================================================================

@dataclass
class SegmentClusterMasksStep:
    """
    Pipeline-Step:
    Erzeugt aus der Cytoplasma-Maske ein 3D-Cluster-Labelbild mittels
    DistanceTransform + local_maxima + cKDTree + Watershed.

    Erwartet:
    - CONFIG (dict) im Kontext
    - MASK_DIRS in der Registry: dict {struktur_name -> pfad_zu_labelmaske}
      mit mindestens einem Eintrag für "cytoplasm" (oder konfiguriertem Key).
    - Optional: BASE_NAME / METADATA in der Registry.

    Produziert:
    - Speichert Cluster-Labels als .npy und .tif
    - Schreibt Pfad zur Cluster-Maske in die Registry
    - Legt cluster_labels im ctx.data ab
    """

    name: str = "build_clusters"

    # Je nach deinem Keys-Enum ggf. anpassen:
    requires = {Keys.CONFIG, Keys.MASK_DIRS}
    produces = {Keys.CLUSTER_MASK_PATH}  # TODO: sicherstellen, dass Keys.CLUSTER_LABELS existiert

    # Default-Parameter für Watershed
    filter_type: str = "mean"
    filter_radius: int = 5
    min_distance: int = 400
    min_cluster_size: int = 1000000

    # Konfig-Schlüssel für Struktur-Namen
    cyto_key_config_name: str = "cells.cytoplasm_mask_key"

    def _get_nested_cfg(self, cfg: Dict, dotted: str) -> Optional[str]:
        cur = cfg
        for part in dotted.split("."):
            if not isinstance(cur, dict) or part not in cur:
                return None
            cur = cur[part]
        return cur

    def run(self, ctx: RunContext) -> None:
        config: Dict = ctx.config
        reg: Dict = ctx.registry
        logger = getattr(ctx, "logger", None)

        # --- 1) Pfade zu Masken laden ---
        mask_paths: Dict[str, str] = reg.latest(Keys.MASK_DIRS) or {}
        if not mask_paths:
            raise RuntimeError("[SegmentClusterMasksStep] Keine MASK_DIRS in Registry gefunden.")

        if logger:
            logger.info(f"[SegmentClusterMasksStep] Verfügbare Masken: {mask_paths}")

        cyto_path = ctx.registry.latest(Keys.MASK_DIRS).get("cytoplasm", None)

        if logger:
            logger.info(f"[SegmentClusterMasksStep] Lade Cytoplasma-Maske aus: {cyto_path}")
        else:
            print(f"[SegmentClusterMasksStep] Lade Cytoplasma-Maske aus: {cyto_path}")

        cytoplasm_labels_3d = tiff.imread(cyto_path).astype(np.int32)

        cluster_mask = ctx.registry.latest(Keys.MASK_DIRS).get("cluster", None)
        if cluster_mask:
            if logger:
                logger.info(f"[SegmentClusterMasksStep] Cluster-Maske bereits vorhanden: {cluster_mask}, überspringe Schritt.")
                cluster_labels_3d = tiff.imread(cluster_mask).astype(np.int32)
                binary_mask = (cluster_labels_3d > 0).astype(np.uint8) 
        else:
            # --- 2) Clustering per Watershed ---
            cluster_labels_3d, binary_mask = segment_clusters_from_cytoplasm_watershed(
                cytoplasm_labels_3d=cytoplasm_labels_3d,
                filter_type=self.filter_type,
                filter_radius=self.filter_radius,
                min_distance=self.min_distance,
                min_cluster_size=self.min_cluster_size,
                logger=logger,
            )

        # --- 3) Speicherpfade vorbereiten ---
        # Versuch, einen base_name aus der Registry zu holen, sonst aus source_image ableiten
        base_name = None
        try:
            base_name = reg.latest("base_name", slot=1)
        except Exception:
            pass

        if not base_name:
            src = config.get("source_image", "")
            base_name = Path(src).stem if src else "cluster_volume"

        cluster_cache_dir = Path(config.get("cluster_cache", ctx.workdir / "clusters"))
        cluster_cache_dir.mkdir(parents=True, exist_ok=True)

        npy_path = cluster_cache_dir / f"{base_name}_cluster_labels.npy"
        tif_path = cluster_cache_dir / f"{base_name}_cluster_labels.tif"
        bin_tif_path = cluster_cache_dir / f"{base_name}_cluster_binary_mask.tif"

        # --- 4) Speichern ---
        np.save(npy_path, cluster_labels_3d)
        tiff.imwrite(str(tif_path), cluster_labels_3d.astype(np.uint16))
        tiff.imwrite(str(bin_tif_path), binary_mask.astype(np.uint16))

        if logger:
            logger.info(f"[SegmentClusterMasksStep] Cluster-Labels gespeichert: {npy_path}")
            logger.info(f"[SegmentClusterMasksStep] Cluster-Labels (TIFF): {tif_path}")
            logger.info(f"[SegmentClusterMasksStep] Binärmaske (TIFF): {bin_tif_path}")
        else:
            print(f"[SegmentClusterMasksStep] Cluster-Labels gespeichert: {npy_path}")

        # --- 5) Registry & ctx.data aktualisieren ---
        # Pfad in Reg istry ablegen (Key ggf. an deine Keys-Enum anpassen)
        
        # wenn du einen Keys-Eintrag hast, z.B. Keys.CLUSTER_MASK_PATH
        reg.put(Keys.CLUSTER_MASK_PATH, str(tif_path))
        
