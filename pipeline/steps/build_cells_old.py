"""
build_cells_step.py

Pipeline-Step, der aus Nuclei- und Cytoplasma-Masken eine schlanke
Zell-Mapping-Tabelle erzeugt (Nucleus_ID ↔ Cytoplasm_IDs + Kenngrößen),
anstatt speicherintensiver Cell-Objekte mit voller 3D-Maske.

Die Masken selbst bleiben in den Segmentierungs-TIFFs und können bei Bedarf
später zur Rekonstruktion einzelner Zellen nachgeladen werden.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Tuple, List
import os
import pickle
from collections import defaultdict
import tifffile
from typing import Union
import numpy as np
import pandas as pd
import ast
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist

try:
    from tqdm import tqdm
except ImportError:
    # Fallback, falls tqdm nicht installiert ist
    def tqdm(x, **kwargs):
        return x

from core.registry import Keys
from core.context import RunContext


# ----------------------------------------------------------------------
# Hilfsfunktion: eigentliche Matching-Logik
# ----------------------------------------------------------------------

def build_cell_mapping_table(
    mask_paths: Dict[str, np.ndarray],
    ctx: Any,
    iou_thresh: float = 0.1,
    dist_thresh: float = 80.0,
    debug: bool = False,
) -> Tuple[pd.DataFrame, List[Any]]:
    """
    Matcht Nuclei- und Cytoplasma-Labels und erzeugt eine Mapping-Tabelle.

    Parameters
    ----------
    mask_data : dict
        Erwartet Einträge:
        - "nuclei_mask": 3D-Integer-Labelbild der Zellkerne
        - "cytoplasm_mask": 3D-Integer-Labelbild der Zellkörper

    config : dict
        Globale Konfiguration, u.a. mit Key "zellen_cache" (Pfad für Cache).
        Falls nicht vorhanden, wird ein Fallback verwendet.

    reg : PathRegistry-ähnliches Objekt
        Wird verwendet, um `base_name` und ggf. Cache-Pfade zu verwalten.

    iou_thresh : float
        Schwellwert für das IoU-Matching im Hungarian-Algorithmus.

    dist_thresh : float
        Maximaler euklidischer Abstand (in Voxelkoordinaten) für den
        Distanz-Fallback (ungematchte Cyto-Labels).

    debug : bool
        Wenn True, wird zusätzlich eine IoU-Debug-Heatmap gerendert.

    Returns
    -------
    cell_table : pandas.DataFrame
        Schlanke Tabelle mit einer Zeile pro Nucleus:
        - Nucleus_ID
        - Cytoplasm_IDs (Liste)
        - Volumina, Intersection, Zentroiden, Polarisation, Valid, Cluster_ID

    error_log : list
        Liste von Einträgen für problematische Zuordnungen (z.B. Cytos ohne Kern).
    """
    masks = mask_paths
    nuclei_labels = tifffile.imread(str(masks["nuclei"]))
    cytoplasm_labels = tifffile.imread(str(masks["cytoplasm"]))

    if nuclei_labels is None or cytoplasm_labels is None:
        raise ValueError("mask_data muss 'nuclei_mask' und 'cytoplasm_mask' enthalten.")

   
    cell_table: pd.DataFrame | None = None
    error_log: List[Any] = []

    print("📊 Berechne Overlap-Tabelle (vektorisiert)...")

    n = nuclei_labels.ravel()
    c = cytoplasm_labels.ravel()
    mask_valid = (n != 0) & (c != 0)
    n = n[mask_valid]
    c = c[mask_valid]

    nuc_ids, n_inv = np.unique(n, return_inverse=True)
    cyto_ids, c_inv = np.unique(c, return_inverse=True)
    K, L = len(nuc_ids), len(cyto_ids)

    overlap_counts = np.bincount(n_inv * L + c_inv, minlength=K * L).reshape(K, L)

    # Objektgrößen
    nuc_sizes = np.bincount(n_inv, minlength=K)
    cyto_sizes = np.bincount(c_inv, minlength=L)

    # IoU-Matrix
    union = nuc_sizes[:, None] + cyto_sizes[None, :] - overlap_counts
    with np.errstate(divide="ignore", invalid="ignore"):
        iou_matrix = np.where(union > 0, overlap_counts / union, 0.0)

    # ------------------------------------------------------------------
    # 2) Hungarian-Matching (maximale IoU)
    # ------------------------------------------------------------------
    print("🔗 Führe Hungarian-Matching durch...")
    row_ind, col_ind = linear_sum_assignment(-iou_matrix)

    matched_cyto = set()
    nuc_to_cyto: dict[int, List[int]] = defaultdict(list)

    for r, c_idx in zip(row_ind, col_ind):
        if iou_matrix[r, c_idx] >= iou_thresh:
            nuc_id = int(nuc_ids[r])
            cyto_id = int(cyto_ids[c_idx])
            nuc_to_cyto[nuc_id].append(cyto_id)
            matched_cyto.add(cyto_id)

    # ------------------------------------------------------------------
    # 3) Distanz-Fallback für nicht gematchte Cytos
    # ------------------------------------------------------------------
    print("📏 Distanz-Fallback für nicht gematchte Cytos...")

    # Zentroiden global berechnen
    print("    Berechne Zentroiden für Nuclei ...")
    nuc_centroids = np.array(
        [np.argwhere(nuclei_labels == nid).mean(axis=0) for nid in nuc_ids]
    )
    print("    Berechne Zentroiden für Cytoplasma ...")
    cyto_centroids = np.array(
        [np.argwhere(cytoplasm_labels == cid).mean(axis=0) for cid in cyto_ids]
    )

    for j, cid in enumerate(tqdm(cyto_ids, desc="Distanz-Fallback", unit="cyto")):
        cid = int(cid)
        if cid in matched_cyto:
            continue

        ccentroid = cyto_centroids[j]
        distances = cdist([ccentroid], nuc_centroids)[0]
        min_idx = int(np.argmin(distances))
        min_dist = float(distances[min_idx])

        if min_dist <= dist_thresh:
            nuc_id = int(nuc_ids[min_idx])
            nuc_to_cyto[nuc_id].append(cid)
            matched_cyto.add(cid)
        else:
            # Cytoplasma konnte keinem Kern zugeordnet werden
            error_log.append(("cyto_without_nucleus", int(cid)))

    # ------------------------------------------------------------------
    # 4) Schlanke Mapping-Tabelle aufbauen
    # ------------------------------------------------------------------
    print("[INFO] Erzeuge Zell-Mapping-Tabelle ...")

    nuc_id_to_idx = {int(nid): i for i, nid in enumerate(nuc_ids)}
    cyto_id_to_idx = {int(cid): j for j, cid in enumerate(cyto_ids)}

    rows: List[Dict[str, Any]] = []

    for nuc_id, cyto_list in tqdm(
        nuc_to_cyto.items(),
        total=len(nuc_to_cyto),
        desc="Mapping-Einträge erzeugen",
    ):
        r = nuc_id_to_idx[nuc_id]

        nuc_vol = int(nuc_sizes[r])
        cyto_vols = [int(cyto_sizes[cyto_id_to_idx[cid]]) for cid in cyto_list]
        combined_cyto_vol = int(np.sum(cyto_vols)) if cyto_vols else 0

        # Overlap / Intersection für alle zugeordneten Cytos
        intersection_px = 0
        for cid in cyto_list:
            c_idx = cyto_id_to_idx[cid]
            intersection_px += int(overlap_counts[r, c_idx])

        intersection_ratio = (
            intersection_px / nuc_vol if nuc_vol > 0 else np.nan
        )

        # Zentroiden
        nuc_centroid = nuc_centroids[r]
        if cyto_list:
            cyto_centroid_vecs = np.array(
                [cyto_centroids[cyto_id_to_idx[cid]] for cid in cyto_list]
            )
            cyto_centroid = cyto_centroid_vecs.mean(axis=0)
        else:
            cyto_centroid = np.array([np.nan, np.nan, np.nan])

        pol_vec = cyto_centroid - nuc_centroid

        # Valid-Definition: alle Kern-Voxel im Cytoplasma
        valid = bool(intersection_px == nuc_vol and nuc_vol > 0)

        rows.append(
            {
                "Nucleus_ID": int(nuc_id),
                "Cytoplasm_IDs": list(map(int, cyto_list)),
                "Nucleus_Volume_px": nuc_vol,
                "Combined_Cytoplasm_Volume_px": combined_cyto_vol,
                "Intersection_Volume_px": int(intersection_px),
                "Intersection_Ratio": float(intersection_ratio)
                if not np.isnan(intersection_ratio)
                else np.nan,
                "Valid": valid,
                "Cluster_ID": None,  # Platzhalter für spätere Cluster-Analyse
                "Nucleus_Centroid_z": float(nuc_centroid[0]),
                "Nucleus_Centroid_y": float(nuc_centroid[1]),
                "Nucleus_Centroid_x": float(nuc_centroid[2]),
                "Cytoplasm_Centroid_z": float(cyto_centroid[0]),
                "Cytoplasm_Centroid_y": float(cyto_centroid[1]),
                "Cytoplasm_Centroid_x": float(cyto_centroid[2]),
                "Polarization_Vector_z": float(pol_vec[0]),
                "Polarization_Vector_y": float(pol_vec[1]),
                "Polarization_Vector_x": float(pol_vec[2]),
            }
        )

    cell_table = pd.DataFrame(rows)

    # ------------------------------------------------------------------
    # 5) Cache & Exporte
    save_dir = ctx.workdir / "cells_matching"
    os.makedirs(save_dir, exist_ok=True)
    base_name = ctx.registry.latest(Keys.BASE_NAME) or "cells"
    cache_path = save_dir / f"{base_name}"
    # ------------------------------------------------------------------
    

    # Optional: Debug-Heatmap der IoU-Matrix
    if debug:
        try:
            import matplotlib.pyplot as plt

            fig, ax = plt.subplots(figsize=(10, 8))
            im = ax.imshow(iou_matrix, cmap="viridis")
            ax.set_xticks(np.arange(len(cyto_ids)))
            ax.set_yticks(np.arange(len(nuc_ids)))
            ax.set_xticklabels(cyto_ids)
            ax.set_yticklabels(nuc_ids)
            plt.setp(ax.get_xticklabels(), rotation=90)

            # Matches markieren
            for r, c_idx in zip(row_ind, col_ind):
                ax.scatter(
                    c_idx,
                    r,
                    s=100,
                    facecolors="none",
                    edgecolors="red",
                    linewidths=2,
                )

            cbar = plt.colorbar(im, ax=ax)
            cbar.set_label("IoU", rotation=-90, va="bottom")
            plt.title("IoU-Matrix mit Matches")
            plt.tight_layout()
            debug_path = os.path.join(
                os.path.dirname(cache_path), "iou_matrix_matches.png"
            )
            plt.savefig(debug_path, dpi=300)
            plt.close(fig)
            print(f"[INFO] IoU-Debug-Heatmap gespeichert nach: {debug_path}")
        except Exception as e:
            print(f"[WARN] Konnte Debug-Heatmap nicht erzeugen: {e}")

    return cell_table, error_log


def relabel_cytoplasm_mask_from_table(
    cell_table: Union[pd.DataFrame, str],
    cyto_mask_path: str,
    ctx : Any,
    out_path: str | None = None,
) -> str:
    """
    Relabelt eine Cytoplasma-Maske so, dass:
    - alle Cytoplasma-Labels ohne zugeordneten Nucleus -> 0 (Hintergrund)
    - alle anderen Cytoplasma-Labels -> Nucleus_ID, zu dem sie gehören.

    Parameters
    ----------
    cell_table : DataFrame oder Pfad zu einer Excel-Datei
        Muss mindestens die Spalten
        - "Nucleus_ID"
        - "Cytoplasm_IDs"
        enthalten.
        "Cytoplasm_IDs" darf entweder eine Python-Liste (in-memory) oder
        ein String wie "[1, 2, 3]" (aus Excel) sein.

    cyto_mask_path : str
        Pfad zur ursprünglichen Cytoplasma-Labelmaske (TIFF).

    out_path : str, optional
        Zielpfad für die relabelte Maske. Wenn None, wird automatisch
        "<cyto_mask_path>_relabeled_by_nuclei.tif" erzeugt.

    Returns
    -------
    out_path : str
        Pfad zur geschriebenen relabelten Maske.
    """
    # --- 1) cell_table laden / normalisieren ---
    if isinstance(cell_table, str):
        df = pd.read_excel(cell_table)
    else:
        df = cell_table.copy()

    if "Nucleus_ID" not in df.columns or "Cytoplasm_IDs" not in df.columns:
        raise ValueError(
            "cell_table muss Spalten 'Nucleus_ID' und 'Cytoplasm_IDs' enthalten."
        )

    # Cytoplasm_IDs können als List oder als String "[1, 2, 3]" vorliegen
    def parse_cyto_list(val):
        if isinstance(val, list):
            return [int(v) for v in val]
        if isinstance(val, str):
            val = val.strip()
            if not val:
                return []
            try:
                parsed = ast.literal_eval(val)
                if isinstance(parsed, (list, tuple)):
                    return [int(v) for v in parsed]
                else:
                    return [int(parsed)]
            except Exception:
                # Fallback: Komma-separiert
                parts = [p.strip() for p in val.split(",") if p.strip()]
                return [int(p) for p in parts]
        if np.isnan(val):
            return []
        return [int(val)]

    df["Cytoplasm_IDs_parsed"] = df["Cytoplasm_IDs"].apply(parse_cyto_list)

    # --- 2) Mapping cyto_id -> nucleus_id aufbauen ---
    cyto_to_nuc: dict[int, int] = {}
    for _, row in df.iterrows():
        nuc_id = int(row["Nucleus_ID"])
        for cid in row["Cytoplasm_IDs_parsed"]:
            cyto_to_nuc[int(cid)] = nuc_id

    # --- 3) Cytoplasma-Maske laden ---
    cyto_mask = tifffile.imread(cyto_mask_path).astype(np.int32)
    max_label = int(cyto_mask.max())

    # --- 4) Lookup-Table (LUT) bauen ---
    # Standard: alles -> 0 (Hintergrund)
    lut = np.zeros(max_label + 1, dtype=np.int32)
    for cid, nid in cyto_to_nuc.items():
        if 0 <= cid <= max_label:
            lut[cid] = int(nid)
        # Labels > max_label werden ignoriert (kommen im Bild nicht vor)

    # --- 5) Relabeln: jedes Pixel bekommt nucleus_id oder 0 ---
    relabeled = lut[cyto_mask]

    # --- 6) Speichern ---
    if out_path is None:
        root, ext = os.path.splitext(cyto_mask_path)
        # falls ext leer ist, default auf .tif
        if not ext:
            ext = ".tif"
        out_path = root + "_relabeled_by_nuclei" + ext

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    tifffile.imwrite(out_path, relabeled.astype(np.int32))

    return out_path


from scipy import ndimage as ndi


def patch_cell_table_with_relabeled_cyto_centroids(
    cell_table: Union[pd.DataFrame, str, Path],
    relabeled_cyto_mask_path: Union[str, Path],
    out_path: Union[str, Path, None] = None,
) -> pd.DataFrame:
    """
    Lädt die relabelte Cytoplasma-Maske (Labels = Nucleus_ID) und ersetzt in der
    bestehenden Cell-Table die Cytoplasm-Centroids (und optional konsistent den
    Polarization-Vector).

    Erwartung:
    - relabeled_cyto_mask enthält Werte: 0 (Background) oder Nucleus_ID.
    - cell_table enthält Spalten:
        Nucleus_ID
        Nucleus_Centroid_z/y/x
        Cytoplasm_Centroid_z/y/x
        Polarization_Vector_z/y/x

    Gibt die gepatchte DataFrame zurück und schreibt optional out_path.
    """
    # --- cell_table laden ---
    if isinstance(cell_table, (str, Path)):
        cell_table_path = Path(cell_table)
        df = pd.read_excel(cell_table_path)
    else:
        df = cell_table.copy()
        cell_table_path = None

    required = {
        "Nucleus_ID",
        "Nucleus_Centroid_z", "Nucleus_Centroid_y", "Nucleus_Centroid_x",
        "Cytoplasm_Centroid_z", "Cytoplasm_Centroid_y", "Cytoplasm_Centroid_x",
        "Polarization_Vector_z", "Polarization_Vector_y", "Polarization_Vector_x",
    }
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Cell-Table fehlt Spalten: {sorted(missing)}")

    # --- relabeled Maske laden ---
    relabeled_cyto_mask_path = Path(relabeled_cyto_mask_path)
    relabeled = tifffile.imread(str(relabeled_cyto_mask_path)).astype(np.int32)

    # --- Zentroiden pro Nucleus_ID berechnen (Label==Nucleus_ID) ---
    nuc_ids = df["Nucleus_ID"].astype(int).unique().tolist()

    # center_of_mass: braucht "input" + labels + index
    ones = np.ones_like(relabeled, dtype=np.uint8)
    coms = ndi.center_of_mass(ones, labels=relabeled, index=nuc_ids)

    # coms ist Liste in gleicher Reihenfolge wie nuc_ids
    cyto_centroid_by_nuc = {
        int(nid): np.array(com, dtype=float) for nid, com in zip(nuc_ids, coms)
    }

    # --- Tabelle patchen ---
    # (A) Cytoplasm_Centroid_* ersetzen
    def get_cyto_com(nid: int) -> np.ndarray:
        v = cyto_centroid_by_nuc.get(int(nid), None)
        if v is None:
            return np.array([np.nan, np.nan, np.nan], dtype=float)
        # Wenn ein Label in relabeled gar nicht vorkommt, kann center_of_mass nan liefern
        if np.any(np.isnan(v)):
            return np.array([np.nan, np.nan, np.nan], dtype=float)
        return v

    cyto_z = []
    cyto_y = []
    cyto_x = []

    pol_z = []
    pol_y = []
    pol_x = []

    for _, row in df.iterrows():
        nid = int(row["Nucleus_ID"])
        nuc_centroid = np.array(
            [row["Nucleus_Centroid_z"], row["Nucleus_Centroid_y"], row["Nucleus_Centroid_x"]],
            dtype=float,
        )

        cyto_centroid = get_cyto_com(nid)

        cyto_z.append(float(cyto_centroid[0]) if not np.isnan(cyto_centroid[0]) else np.nan)
        cyto_y.append(float(cyto_centroid[1]) if not np.isnan(cyto_centroid[1]) else np.nan)
        cyto_x.append(float(cyto_centroid[2]) if not np.isnan(cyto_centroid[2]) else np.nan)

        # (B) Polarisationsvektor konsistent neu berechnen
        if np.any(np.isnan(cyto_centroid)) or np.any(np.isnan(nuc_centroid)):
            pol = np.array([np.nan, np.nan, np.nan], dtype=float)
        else:
            pol = cyto_centroid - nuc_centroid

        pol_z.append(float(pol[0]) if not np.isnan(pol[0]) else np.nan)
        pol_y.append(float(pol[1]) if not np.isnan(pol[1]) else np.nan)
        pol_x.append(float(pol[2]) if not np.isnan(pol[2]) else np.nan)

    df["Cytoplasm_Centroid_z"] = cyto_z
    df["Cytoplasm_Centroid_y"] = cyto_y
    df["Cytoplasm_Centroid_x"] = cyto_x

    df["Polarization_Vector_z"] = pol_z
    df["Polarization_Vector_y"] = pol_y
    df["Polarization_Vector_x"] = pol_x

    # --- optional speichern ---
    if out_path is not None:
        out_path = Path(out_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_excel(out_path, index=False)
    elif cell_table_path is not None:
        # Wenn Pfad gegeben war und out_path=None: überschreiben wir NICHT automatisch.
        # (Konservativ – damit nichts „still“ überschrieben wird.)
        pass

    return df

# ----------------------------------------------------------------------
# Pipeline-Step: Integration in deine Architektur
# ----------------------------------------------------------------------

@dataclass
class BuildCellsTableStep:
    """
    Pipeline-Step: Erzeugt aus Nuclei- und Cytoplasma-Masken eine
    Zell-Mapping-Tabelle und legt sie im Kontext ab.

    Erwartet:
    - ctx.data[Keys.MASK_DATA] mit Einträgen "nuclei_mask", "cytoplasm_mask"
    - ctx.config (dict)
    - ctx.registry (PathRegistry)

    Produziert:
    - ctx.data[Keys.CELL_TABLE] : pandas.DataFrame
    - ctx.data[Keys.ERROR_LOG]  : Liste von Fehler-Einträgen
    """

    name: str = "build_cells"
    requires = {Keys.CONFIG, Keys.MASK_DATA}
    produces = {Keys.CELL_TABLE, Keys.ERROR_LOG}

    iou_thresh: float = 0.1
    dist_thresh: float = 80.0
    debug: bool = False

    def run(self, ctx: RunContext) -> None:
        mask_paths = ctx.registry.latest(Keys.MASK_DIRS)

        cell_table, error_log = build_cell_mapping_table(
            mask_paths=mask_paths,
            ctx = ctx,
            iou_thresh=self.iou_thresh,
            dist_thresh=self.dist_thresh,
            debug=self.debug,
        )
        
        save_dir = ctx.workdir / "cells_matching"
        os.makedirs(save_dir, exist_ok=True)
        base_name = ctx.registry.latest(Keys.BASE_NAME) or "cells"
        save_path: Path = save_dir / f"{base_name}_cell_table.xlsx"
        cell_table.to_excel(save_path, index=False)
        
        ctx.registry.put(Keys.CELL_TABLE, save_path)
        ctx.registry.put(Keys.ERROR_LOG, error_log)
        
        
        # Hier nutzen wir die in-memory cell_table
        out_relabel = relabel_cytoplasm_mask_from_table(
            cell_table=cell_table,
            cyto_mask_path=mask_paths["cytoplasm"],
            ctx = ctx,
            out_path= save_dir / f"{base_name}_cytoplasm_relabeled_masks.tif" # automatisch Suffix verwenden
        )
        ctx.registry.put(Keys.RELABELED_MASK_DIRS, out_relabel)

        logger = getattr(ctx, "logger", None)
        if logger:
            logger.info(f"[BuildCellsTableStep] Relabelte Cytoplasma-Maske: {out_relabel}")
        else:
            print(f"[BuildCellsTableStep] Relabelte Cytoplasma-Maske: {out_relabel}")

        patch_cell_table_with_relabeled_cyto_centroids(
            cell_table=cell_table,
            relabeled_cyto_mask_path=out_relabel,
            out_path= save_dir / f"{base_name}_patched_cell_table.xlsx",  # Überschreiben der ursprünglichen Tabelle
        )

        ctx.registry.put(Keys.PATCHED_CELL_TABLE, save_dir / f"{base_name}_patched_cell_table.xlsx")
        # Optional: Logging über deinen zentralen Logger
        logger = getattr(ctx, "logger", None)
        if logger is not None:
            logger.info(
                f"[BuildCellsTableStep] Fertig: {len(cell_table)} Einträge "
                f"(Errors: {len(error_log)})"
            )
        else:
            print(
                f"[BuildCellsTableStep] Fertig: {len(cell_table)} Einträge "
                f"(Errors: {len(error_log)})"
            )
