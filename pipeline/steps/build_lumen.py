from dataclasses import dataclass
from pathlib import Path
from sys import flags
from typing import Dict, Tuple, Optional, Any, List

import os
import numpy as np
import pandas as pd
import tifffile as tiff
from scipy import ndimage as ndi
from scipy.spatial import cKDTree

from skimage.filters import median
from skimage.morphology import ball
from skimage.segmentation import watershed
from skimage.measure import regionprops, marching_cubes, mesh_surface_area
from vispy import config

from core.context import RunContext
from core.registry import Keys
from core.flags import FlagSet

from typing import Dict, Tuple, Optional
import numpy as np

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

    Returns
    -------
    cluster_labels_3d : np.ndarray
        3D-Labelbild mit Cluster-IDs (0=Hintergrund). (hier: WS-Cluster)
    binary_mask : np.ndarray
        3D-Binärmaske (0/1), die dem verwendeten Cytoplasma-Volumen entspricht.
    """
    if logger:
        logger.info(
            f"[ClusterWatershed] Starte Clustering: "
            f"filter_type={filter_type}, filter_radius={filter_radius}, "
            f"min_distance={min_distance}, min_cluster_size={min_cluster_size}"
        )

    if cytoplasm_labels_3d.ndim != 3:
        raise ValueError("cytoplasm_labels_3d muss 3D sein (Z,Y,X).")

    # === Binärmaske ===
    binary_mask = (cytoplasm_labels_3d > 0).astype(np.uint8)

    # === Optionales Filtern ===
    if filter_type == "median":
        selem = ball(filter_radius)
        binary_mask = median(binary_mask, selem)
    elif filter_type == "mean":
        kernel = np.ones((2 * filter_radius + 1,) * 3, dtype=float)
        kernel /= kernel.size
        binary_mask = (ndi.convolve(binary_mask.astype(float), kernel) > 0.5).astype(np.uint8)
    elif filter_type in (None, "None"):
        pass
    else:
        if logger:
            logger.warning(f"[ClusterWatershed] Unbekannter filter_type={filter_type}, ignoriere Filter.")

    # === Distance Transform ===
    distance = ndi.distance_transform_edt(binary_mask)
    if logger:
        logger.info(f"[ClusterWatershed] Max Distance: {float(distance.max()):.2f}")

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
            if i in idx:
                idx.remove(i)
            keep[idx] = False
        coords = coords[keep]

    if logger:
        logger.info(f"[ClusterWatershed] Seeds nach min_distance-Filter: {len(coords)}")

    # === Marker erstellen ===
    markers = np.zeros_like(binary_mask, dtype=np.int32)
    for i, (z, y, x) in enumerate(coords, start=1):
        markers[z, y, x] = i

    # === Watershed ===
    cluster_labels_3d = watershed(-distance, markers, mask=binary_mask).astype(np.int32)

    # === Kleine Cluster rausfiltern ===
    if min_cluster_size > 0:
        props = regionprops(cluster_labels_3d)
        remove_ids = [p.label for p in props if p.area < min_cluster_size and p.label != 0]
        if remove_ids:
            cluster_labels_3d[np.isin(cluster_labels_3d, remove_ids)] = 0
            # Re-label zu durchgehenden IDs
            cluster_labels_3d, _ = ndi.label(cluster_labels_3d > 0)
            cluster_labels_3d = cluster_labels_3d.astype(np.int32)

    n_clusters = int(cluster_labels_3d.max()) if cluster_labels_3d.size > 0 else 0
    if logger:
        logger.info(
            f"[ClusterWatershed] Clustering abgeschlossen -> {n_clusters} Cluster "
            f"(min_size={min_cluster_size}, min_distance={min_distance}, filter={filter_type})"
        )

    return cluster_labels_3d, binary_mask

def segment_clusters_from_cytoplasm_relabel(
    cytoplasm_labels_3d: np.ndarray,
    logger=None,
) -> np.ndarray:
    """
    Erzeugt aus einer Cytoplasma-Labelmaske eine einfache Cluster-Maske,
    indem alle Nicht-Null-Labels zu einem einzigen Label (1) zusammengefasst werden.

    Parameters
    ----------
    cytoplasm_labels_3d : np.ndarray
        3D-Labelbild der Cytoplasma-Segmentierung (Z, Y, X), 0 = Hintergrund.
    logger : optional
        Optionaler Logger für Statusmeldungen.

    Returns
    -------
    cluster_labels_3d : np.ndarray
        3D-Labelbild mit:
          - 0 = Hintergrund
          - 1 = gesamtes vorhandenes Cytoplasma
    """
    if logger:
        logger.info("[ClusterRelabel] Starte einfaches Relabeling aller Nicht-Null-Labels zu 1.")

    if cytoplasm_labels_3d.ndim != 3:
        raise ValueError("cytoplasm_labels_3d muss 3D sein (Z,Y,X).")

    cluster_labels_3d = (cytoplasm_labels_3d > 0).astype(np.int32)

    n_foreground_voxels = int(np.count_nonzero(cluster_labels_3d))
    n_clusters = int(cluster_labels_3d.max()) if cluster_labels_3d.size > 0 else 0

    if logger:
        logger.info(
            f"[ClusterRelabel] Relabeling abgeschlossen -> {n_clusters} Cluster "
            f"(Foreground-Voxel: {n_foreground_voxels})"
        )

    return cluster_labels_3d


def _remove_components_touching_border(binary: np.ndarray) -> np.ndarray:
    """
    Entfernt zusammenhängende Komponenten (3D), die den Rand des Arrays berühren.
    (Wichtig gegen "Lecks": wenn die Void nach außen offen ist, ist es kein Lumen.)
    """
    lab, n = ndi.label(binary)
    if n == 0:
        return binary

    border = np.zeros_like(binary, dtype=bool)
    border[0, :, :] = True
    border[-1, :, :] = True
    border[:, 0, :] = True
    border[:, -1, :] = True
    border[:, :, 0] = True
    border[:, :, -1] = True

    touching = np.unique(lab[border & (lab > 0)])
    if touching.size == 0:
        return binary

    out = binary.copy()
    for t in touching:
        out[lab == t] = False
    return out



    if V_um3 <= 0:
        return 0.0
    return float(2.0 * ((3.0 * V_um3) / (4.0 * np.pi)) ** (1.0 / 3.0))



    if V_um3 <= 0 or A_um2 <= 0:
        return 0.0
    return float((np.pi ** (1.0 / 3.0)) * ((6.0 * V_um3) ** (2.0 / 3.0)) / A_um2)


def compute_lumen_per_cluster(
    cluster_labels: np.ndarray,
    voxel_size_um: Tuple[float, float, float],
    closing_iters: int = 1,
    closing_connectivity: int = 1,
    lumen_min_voxels: int = 200,
    keep_largest_component: bool = True,
    logger=None,
) -> Tuple[np.ndarray, Dict[int, Dict[str, float]]]:
    """
    Berechnet Lumen pro Cluster-ID via:
      M = (cluster==cid)
      M (optional closing) -> fill_holes -> L = filled - M
      border-touching components entfernen, min_size, largest component (optional)

    Output:
      lumen_labels: 0 bg, cid = Lumen des Cluster cid
      metrics: pro cid Volumen/Surface/Sphericity/Anzahl Komponenten
    """
    assert cluster_labels.ndim == 3
    dz, dy, dx = map(float, voxel_size_um)
    voxel_vol_um3 = dz * dy * dx

    lumen_labels = np.zeros_like(cluster_labels, dtype=np.int32)
    metrics: Dict[int, Dict[str, float]] = {}

    props = regionprops(cluster_labels.astype(np.int32))
    struct = ndi.generate_binary_structure(rank=3, connectivity=closing_connectivity)

    for p in props:
        cid = int(p.label)
        if cid == 0:
            continue

        z0, y0, x0, z1, y1, x1 = p.bbox
        sl = (slice(z0, z1), slice(y0, y1), slice(x0, x1))

        M = (cluster_labels[sl] == cid)

        if closing_iters and closing_iters > 0:
            M = ndi.binary_closing(M, structure=struct, iterations=closing_iters)

        filled = ndi.binary_fill_holes(M)
        L = filled & (~M)

        # remove open-to-outside voids
        #L = _remove_components_touching_border(L)

        # component labeling (for count + filtering)
        lab, n = ndi.label(L)

        # filter small voids
        if lumen_min_voxels > 0 and n > 0:
            sizes = ndi.sum(np.ones_like(lab, dtype=np.int32), lab, index=np.arange(1, n + 1))
            keep_ids = (np.where(sizes >= lumen_min_voxels)[0] + 1).astype(int)
            L = np.isin(lab, keep_ids)
            lab, n = ndi.label(L)

        lumen_labels[sl][L] = cid

    return lumen_labels


def relabel_lumen_by_overlap_with_cp_clusters(
    ws_lumen_labels: np.ndarray,
    cp_cluster_labels: np.ndarray,
    overlap_thresh: float = 0.9,
    background: int = 0,
    logger=None,
) -> Tuple[np.ndarray, Dict[int, int], Dict[int, float]]:
    """
    Relabelt jedes Lumen-Objekt (ws_lumen_labels) zu einer CP-Cluster-ID,
    wenn der Anteil der Lumen-Voxel, die in einem CP-Cluster liegen, >= overlap_thresh ist.

    Overlap-Definition:
        overlap_frac(L, C) = |L ∩ C| / |L|

    Parameters
    ----------
    ws_lumen_labels : np.ndarray
        3D Labelbild (Z,Y,X). 0=Hintergrund, >0=Lumen-ID (jede ID = ein Lumen-Objekt).
    cp_cluster_labels : np.ndarray
        3D Labelbild (Z,Y,X). 0=Hintergrund, >0=Cellpose-Cluster-ID.
    overlap_thresh : float
        Schwelle für overlap_frac(L, best_cluster).
    background : int
        Hintergrundwert (typisch 0).
    Returns
    -------
    lumen_cp_labels : np.ndarray
        3D Labelbild, in dem Lumen-Voxel die CP-Cluster-ID tragen (sonst 0).
        Wenn ein Lumen die Schwelle nicht erreicht, bleibt es 0.
    lumen_to_cp : Dict[int,int]
        Mapping lumen_id -> cp_cluster_id (nur gemappte Lumina).
    lumen_best_frac : Dict[int,float]
        Mapping lumen_id -> best_overlap_frac (nur gemappte Lumina).
    """
    if ws_lumen_labels.shape != cp_cluster_labels.shape:
        raise ValueError("ws_lumen_labels und cp_cluster_labels müssen dieselbe shape haben.")
    if ws_lumen_labels.ndim != 3:
        raise ValueError("Erwarte 3D-Arrays (Z,Y,X).")
    if not (0.0 <= overlap_thresh <= 1.0):
        raise ValueError("overlap_thresh muss zwischen 0 und 1 liegen.")

    lumen_cp_labels = np.zeros_like(ws_lumen_labels, dtype=np.int32)
    lumen_to_cp: Dict[int, int] = {}
    lumen_best_frac: Dict[int, float] = {}

    lumen_ids = np.unique(ws_lumen_labels)
    lumen_ids = lumen_ids[lumen_ids != background]

    if lumen_ids.size == 0:
        if logger:
            logger.warning("[Lumen2CP] Keine Lumen-IDs in ws_lumen_labels gefunden.")
        return lumen_cp_labels, lumen_to_cp, lumen_best_frac

    # Iteriere über Lumina (IDs)
    for lid in lumen_ids:
        lid = int(lid)
        lumen_mask = (ws_lumen_labels == lid)
        lumen_size = int(lumen_mask.sum())
        if lumen_size == 0:
            continue

        # Welche CP-IDs liegen unter den Lumen-Voxeln?
        cp_vals = cp_cluster_labels[lumen_mask]
        # Hintergrund raus
        cp_vals = cp_vals[cp_vals != background]
        if cp_vals.size == 0:
            # Lumen liegt komplett außerhalb CP-Cluster (oder CP ist 0 dort)
            continue

        # best CP per Mehrheitsanteil
        cp_ids, counts = np.unique(cp_vals, return_counts=True)
        best_idx = int(np.argmax(counts))
        best_cp = int(cp_ids[best_idx])
        best_overlap = float(counts[best_idx] / max(1, lumen_size))

        if best_overlap >= overlap_thresh:
            lumen_cp_labels[lumen_mask] = best_cp
            lumen_to_cp[lid] = best_cp
            lumen_best_frac[lid] = best_overlap

    if logger:
        logger.info(
            f"[Lumen2CP] Gemappte Lumina: {len(lumen_to_cp)} / {len(lumen_ids)} "
            f"(overlap_thresh={overlap_thresh})"
        )
        if len(lumen_best_frac) > 0:
            top = sorted(lumen_best_frac.items(), key=lambda x: x[1], reverse=True)[:5]
            logger.info(f"[Lumen2CP] Top overlaps (lumen_id -> frac): {top}")

    return lumen_cp_labels, lumen_to_cp, lumen_best_frac


def lumen_metrics_from_label_image(
    lumen_labels: np.ndarray,
    voxel_size_um: tuple[float, float, float],
    min_voxels: int = 50,
    use_largest_component: bool = True,
    logger=None,
) -> pd.DataFrame:
    """
    Berechnet pro Lumen-ID (Labelwert) Volumen, Oberfläche, Sphärizität, äquivalenten Durchmesser.

    lumen_labels: 3D (Z,Y,X), 0=bg, >0 = Lumen-ID (z.B. Cluster-ID)
    voxel_size_um: (dz, dy, dx)
    """
    if lumen_labels.ndim != 3:
        raise ValueError("lumen_labels muss 3D sein (Z,Y,X).")

    dz, dy, dx = map(float, voxel_size_um)
    voxel_vol_um3 = dz * dy * dx

    ids = np.unique(lumen_labels)
    ids = ids[ids != 0]

    rows = []
    for lid in ids:
        lid = int(lid)
        mask = (lumen_labels == lid)
        nvox = int(mask.sum())
        if nvox < min_voxels:
            continue

        # Optional: nur größte zusammenhängende Lumen-Komponente (stabiler für Oberfläche)
        if use_largest_component:
            lab, n = ndi.label(mask)
            if n > 1:
                sizes = ndi.sum(np.ones_like(lab, dtype=np.int32), lab, index=np.arange(1, n + 1))
                largest = int(np.argmax(sizes) + 1)
                mask = (lab == largest)
                nvox = int(mask.sum())
                if nvox < min_voxels:
                    continue

        V_um3 = float(nvox * voxel_vol_um3)

        # Diameter (equivalent sphere)
        D_eq_um = float(2.0 * ((3.0 * V_um3) / (4.0 * np.pi)) ** (1.0 / 3.0)) if V_um3 > 0 else 0.0

        # Surface area via marching cubes
        # NOTE: marching_cubes expects "surface at level". For boolean mask use float and level=0.5
        A_um2 = 0.0
        sph = 0.0
        try:
            vol = mask.astype(np.float32)
            verts, faces, normals, values = marching_cubes(vol, level=0.5, spacing=(dz, dy, dx))
            A_um2 = float(mesh_surface_area(verts, faces))
            if A_um2 > 0 and V_um3 > 0:
                sph = float((np.pi ** (1.0 / 3.0)) * ((6.0 * V_um3) ** (2.0 / 3.0)) / A_um2)
        except Exception as e:
            if logger:
                logger.warning(f"[LumenMetrics] marching_cubes failed for id={lid}: {e}")

        rows.append(
            dict(
                Lumen_ID=lid,
                lumen_voxels=float(nvox),
                lumen_volume_um3=V_um3,
                lumen_surface_um2=float(A_um2),
                lumen_sphericity=float(sph),
                lumen_Deq_um=float(D_eq_um),
            )
        )

    df = pd.DataFrame(rows).sort_values("Lumen_ID").reset_index(drop=True)
    if logger:
        logger.info(f"[LumenMetrics] computed metrics for {len(df)} lumina (min_voxels={min_voxels})")
    return df


def patch_cluster_table_with_lumen_metrics(
    cluster_table_path: str | Path,
    lumen_df: pd.DataFrame,
    out_path: str | Path | None = None,
    cluster_id_col: str = "Cluster_ID",
    lumen_id_col: str = "Lumen_ID",
    logger=None,
) -> tuple[pd.DataFrame, Path]:
    """
    Lädt bestehende Excel-Tabelle, erweitert sie um Lumen-Metrik-Spalten und schreibt sie wieder weg.

    Mapping:
      table[cluster_id_col]  --> lumen_df[lumen_id_col]
    Für jede Metrik-Spalte in lumen_df wird eine neue Spalte in der Tabelle angelegt.
    """
    cluster_table_path = Path(cluster_table_path)
    if out_path is None:
        out_path = cluster_table_path.with_name(cluster_table_path.stem + "_with_lumen.xlsx")
    out_path = Path(out_path)

    df = pd.read_excel(cluster_table_path)

    if cluster_id_col not in df.columns:
        raise KeyError(
            f"Spalte '{cluster_id_col}' nicht in Cluster-Tabelle gefunden. "
            f"Verfügbare Spalten: {list(df.columns)}"
        )
    if lumen_id_col not in lumen_df.columns:
        raise KeyError(
            f"Spalte '{lumen_id_col}' nicht in lumen_df gefunden. "
            f"Verfügbare Spalten: {list(lumen_df.columns)}"
        )

    # IDs sauber auf int bringen (aber NaNs in Cluster_ID zulassen)
    cluster_ids = pd.to_numeric(df[cluster_id_col], errors="coerce")

    lumen_df2 = lumen_df.copy()
    lumen_df2[lumen_id_col] = pd.to_numeric(lumen_df2[lumen_id_col], errors="coerce").astype("Int64")

    # Alle "Metrik"-Spalten aus lumen_df (alles außer Lumen_ID)
    metric_cols = [c for c in lumen_df2.columns if c != lumen_id_col]

    # Lookup-Tabellen (dict: lumen_id -> value) pro Metrik bauen
    lumen_df2 = lumen_df2.dropna(subset=[lumen_id_col])
    lumen_df2[lumen_id_col] = lumen_df2[lumen_id_col].astype(int)

    for col in metric_cols:
        lut = dict(zip(lumen_df2[lumen_id_col].astype(int).tolist(), lumen_df2[col].tolist()))
        # neue Spalte im df: map Cluster_ID -> value
        df[col] = cluster_ids.map(lambda x: lut.get(int(x), np.nan) if pd.notna(x) else np.nan)

    # Speichern
    df.to_excel(out_path, index=False)

    if logger:
        logger.info(
            f"[LumenExcel] Cluster-Tabelle gepatcht: {cluster_table_path.name} -> {out_path.name} "
            f"(added_cols={metric_cols})"
        )

    return df, out_path



@dataclass
class BuildLumenMasksStep:
    """
    Pipeline-Step zum Erstellen von Lumen-Masken.

    Ablauf:
      1) Watershed-Clustering auf Cytoplasma-Labelmaske -> WS-Cluster (ohne Lumen)
      2) Lumen pro WS-Cluster via fill_holes(M) - M
      3) Optional: Zuordnung WS-Cluster -> Cellpose-Cluster (Overlap)
         und Um-Labeln der Lumenmaske, sodass Lumen-ID = Cellpose-Cluster-ID
      4) Charakterisierung pro Cluster: Volumen, D_eq, Sphärizität, #Komponenten
      5) Eintragen in bestehende Excel-Tabelle (zellbasiert): pro Zeile anhand Cluster_ID

    Inputs:
      - RELABELED_MASK_DIRS: muss cytoplasm enthalten (Pfad)
      - CLUSTER_MASK_PATH: Cellpose-Cluster-Labels (optional fürs Mapping, aber in deinem requires enthalten)
      - PATCHED_CELL_TABLE oder CLUSTER_TABLE: Tabelle mit Cluster_ID pro Zelle

    Outputs:
      - LUMEN_MASK_PATH: Lumen-Labels (0=bg, id=Cluster)
      - PATCHED_CELL_TABLE: Tabelle erweitert um Cluster-Lumen-Metriken
    """

    name: str = "build_lumen"

    requires = {Keys.CONFIG, Keys.CLUSTER_MASK_PATH, Keys.RELABELED_MASK_DIRS, Keys.CLUSTER_TABLE}
    produces = {Keys.PATCHED_CELL_TABLE, Keys.LUMEN_MASK_PATH}

    # Watershed Parameter
    filter_type: str = "mean"
    filter_radius: int = 5
    min_distance: int = 300
    min_cluster_size: int = 5000

    # Lumen-Parameter
    lumen_closing_iters: int = 2
    lumen_closing_connectivity: int = 3
    lumen_min_voxels: int = 5000
    keep_largest_component: bool = False

    # ClusterExtraction Parameter 
    ws_cluster_extract: bool = True
    relabel_cluster_extract: bool = False

    cellpose_cluster_segmentation_tf: bool = True


    def run(self, ctx: RunContext) -> None:
        log = getattr(ctx, "logger", None)
        if log:
            log.info(f"[{self.name}] Starte BuildLumenMasksStep …")

        meta = ctx.registry.latest(Keys.METADATA) or {}
        voxel_size_um = tuple(meta.get("voxel_size_um", (1.0, 1.0, 1.0)))
        dz, dy, dx = map(float, voxel_size_um)

        base_name = ctx.registry.latest(Keys.BASE_NAME) or "sample"
        out_dir = Path(ctx.workdir) / "lumen"

        # --- Cytoplasma relabeled laden ---
        cyto_path = ctx.registry.latest(Keys.RELABELED_MASK_DIRS) or {}
        if not cyto_path:
            raise RuntimeError(f"[{self.name}] Kein Pfad in Keys.RELABELED_MASK_DIRS gefunden.")

        cytoplasm_labels_3d = tiff.imread(cyto_path).astype(np.int32)

        if log:
            log.info(f"[{self.name}] Cytoplasm relabeled geladen: {cyto_path} | shape={cytoplasm_labels_3d.shape}")

        # --- Cellpose-Cluster laden (für Mapping/Referenz) ---
        cp_cluster_path = ctx.registry.latest(Keys.CLUSTER_MASK_PATH)
        if not cp_cluster_path:
            raise RuntimeError(f"[{self.name}] Kein Pfad in Keys.CLUSTER_MASK_PATH gefunden.")
        cp_cluster_labels = tiff.imread(str(cp_cluster_path)).astype(np.int32)

        if log:
            log.info(f"[{self.name}] Cellpose-Cluster geladen: {cp_cluster_path} | max={int(cp_cluster_labels.max())}")

        if self.cellpose_cluster_segmentation_tf:

            # === 1) WS-Cluster aus Cytoplasma via Watershed ===
            if self.ws_cluster_extract:
                ws_cluster_labels, _binary_mask = segment_clusters_from_cytoplasm_watershed(
                    cytoplasm_labels_3d=cytoplasm_labels_3d,
                    filter_type=self.filter_type,
                    filter_radius=self.filter_radius,
                    min_distance=self.min_distance,
                    min_cluster_size=self.min_cluster_size,
                    logger=log,
                )
            if self.relabel_cluster_extract:
                ws_cluster_labels = segment_clusters_from_cytoplasm_relabel(
                    cytoplasm_labels_3d=cytoplasm_labels_3d,
                    logger=log,
                )


            # (optional) WS-Cluster speichern (Debug/Weiterverwendung)
            base_name = ctx.registry.latest(Keys.BASE_NAME) or "sample"
            out_dir = Path(ctx.workdir) / "lumen"
            out_dir.mkdir(parents=True, exist_ok=True)

            ws_path = out_dir / f"{base_name}_ws_clusters.tif"
            tiff.imwrite(str(ws_path), ws_cluster_labels.astype(np.int32))
            ctx.registry.put(Keys.WATERSHED_CLUSTER_LABELS, ws_path)  
            if log:
                log.info(f"[{self.name}] WS-Cluster gespeichert: {ws_path}")

        else:
            ws_cluster_labels = tiff.imread(str(cp_cluster_path)).astype(np.int32)


        # === 2) Lumen pro WS-Cluster berechnen ===
        ws_lumen_labels = compute_lumen_per_cluster(
            cluster_labels=ws_cluster_labels,
            voxel_size_um=voxel_size_um,
            closing_iters=self.lumen_closing_iters,
            closing_connectivity=self.lumen_closing_connectivity,
            lumen_min_voxels=self.lumen_min_voxels,
            keep_largest_component=self.keep_largest_component,
            logger=log,
        )

        # === 3) Optional: WS-Lumen -> Cellpose-Cluster-IDs um-labeln ===
        if self.cellpose_cluster_segmentation_tf:
            lumen_labels_final, lumen_to_cp, lumen_best_frac = relabel_lumen_by_overlap_with_cp_clusters(
                ws_lumen_labels=ws_lumen_labels,
                cp_cluster_labels=cp_cluster_labels,
                overlap_thresh=0.7,
                logger=ctx.logger
            )
        else:
            lumen_labels_final = ws_lumen_labels

        
        # === 4) Lumen-Maske speichern ===
        lumen_path = out_dir / f"{base_name}_lumen_labels.tif"
        tiff.imwrite(str(lumen_path), lumen_labels_final.astype(np.int32))
        ctx.registry.put(Keys.LUMEN_MASK_PATH, lumen_path)

        if log:
            log.info(f"[{self.name}] Lumen-Maske gespeichert: {lumen_path}")

        lumen_df = lumen_metrics_from_label_image(
            lumen_labels=lumen_labels_final,
            voxel_size_um=voxel_size_um,
            min_voxels=200,              # gerne an deine lumen_min_voxels anlehnen
            use_largest_component=True,  # macht Oberfläche deutlich stabiler
            logger=log,
        )

        ctx.logger.info(f"[LumenMetrics] Head:\n{lumen_df.head(10)}")

        # --- Cluster-Tabelle laden (kommt bei dir über den Key CLUSTER_TABLE) ---
        cluster_table_path = ctx.registry.latest(Keys.CLUSTER_TABLE)
        if not cluster_table_path:
            raise RuntimeError(f"[{self.name}] Kein Pfad in Keys.CLUSTER_TABLE gefunden.")

        # --- Patchen & speichern ---
        patched_df, patched_path = patch_cluster_table_with_lumen_metrics(
            cluster_table_path=cluster_table_path,
            lumen_df=lumen_df,
            out_path=out_dir / f"{base_name}_cells_with_clusters_and_lumen.xlsx",
            cluster_id_col="Cluster_ID",
            lumen_id_col="Lumen_ID",
            logger=log,
        )

        # Registry updaten (je nachdem wie du es in der Pipeline weiterreichst)
        ctx.registry.put(Keys.PATCHED_CELL_TABLE, patched_path)

        if log:
            log.info(f"[{self.name}] PATCHED_CELL_TABLE gesetzt: {patched_path}")