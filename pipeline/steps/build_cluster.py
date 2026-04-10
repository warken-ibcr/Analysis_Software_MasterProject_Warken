from dataclasses import dataclass
from pathlib import Path
from typing import List, Tuple, Dict, Any

import os
import pickle

import numpy as np
import pandas as pd
import tifffile as tiff
from skimage.measure import regionprops
import matplotlib.pyplot as plt

from core.context import RunContext
from core.registry import Keys


# ============================================================
# Kernfunktion: schnelle Zuordnung Nuklei -> Cluster
# ============================================================

import os
import numpy as np
import pandas as pd
from typing import Tuple, Dict, List, Any
from skimage.measure import regionprops
import matplotlib.pyplot as plt

import os
import ast
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from skimage.measure import regionprops


def _parse_xyz_cell_to_zyx(value) -> np.ndarray:
    """
    Liest einen Tabellenwert im Format [x, y, z] und gibt np.array([z, y, x]) zurück.
    Unterstützt:
    - Liste/Tuple/ndarray
    - String wie "[1.0, 2.0, 3.0]"
    """
    if value is None:
        return np.array([np.nan, np.nan, np.nan], dtype=float)

    try:
        if pd.isna(value):
            return np.array([np.nan, np.nan, np.nan], dtype=float)
    except Exception:
        pass

    parsed = value

    if isinstance(value, str):
        s = value.strip()
        if not s:
            return np.array([np.nan, np.nan, np.nan], dtype=float)
        try:
            parsed = ast.literal_eval(s)
        except Exception:
            return np.array([np.nan, np.nan, np.nan], dtype=float)

    if isinstance(parsed, np.ndarray):
        parsed = parsed.tolist()

    if isinstance(parsed, (list, tuple)) and len(parsed) == 3:
        try:
            x = float(parsed[0])
            y = float(parsed[1])
            z = float(parsed[2])
            return np.array([z, y, x], dtype=float)
        except Exception:
            return np.array([np.nan, np.nan, np.nan], dtype=float)

    return np.array([np.nan, np.nan, np.nan], dtype=float)


def _zyx_to_xyz_list(arr_zyx: np.ndarray) -> List[float]:
    """
    Wandelt [z, y, x] -> [x, y, z] für Tabellenexport.
    """
    arr_zyx = np.asarray(arr_zyx, dtype=float)
    if arr_zyx.shape != (3,) or np.any(np.isnan(arr_zyx)):
        return [np.nan, np.nan, np.nan]

    z, y, x = arr_zyx
    return [float(x), float(y), float(z)]


def assign_clusters_to_cell_table(
    nuclei_labels: np.ndarray,
    cluster_labels: np.ndarray,
    cell_table: pd.DataFrame,
    voxel_size_um: Tuple[float, float, float] = (1.0, 1.0, 1.0),
    min_frac: float = 0.8,
    debug: bool = True,
    excel_path: str | None = None,
) -> Tuple[pd.DataFrame, List[tuple]]:
    """
    Weist jeder Zelle (Zeile in cell_table, identifiziert über Nucleus_ID) einen Cluster zu,
    basierend auf OverlapFrac(N→C) = |N ∩ C| / |N|.

    Erwartet bevorzugt neue Spalten im cell_table:
    - Nucleus_Centroid_xyz         (Format [x, y, z])
    - Polarization_Vector_xyz      (Format [x, y, z])

    Fallback-kompatibel zu alten Spalten:
    - Nucleus_Centroid_z/y/x
    - Polarization_Vector_z/y/x

    Neue Ausgabespalten:
    - Cluster_ID
    - OverlapFrac_N_in_C
    - Cluster_Centroid_xyz
    - Cluster_Centroid_um_xyz
    - Radial_Vector_xyz
    - Radial_Vector_um_xyz
    - Angle_deg
    - Angle_Mode
    """
    assert nuclei_labels.ndim == 3 and cluster_labels.ndim == 3, "Labels müssen (Z,Y,X) sein."
    dz, dy, dx = map(float, voxel_size_um)

    # --- Schritt 1: nur Voxel betrachten, wo Nucleus UND Cluster > 0 ---
    n = nuclei_labels.ravel()
    c = cluster_labels.ravel()
    mask = (n != 0) & (c != 0)
    n = n[mask]
    c = c[mask]
    print("[INFO] Gemeinsame Voxel (N & C > 0):", mask.sum())

    if n.size == 0:
        print("[WARN] Keine Überlappung zwischen Nuklei und Clustern gefunden.")
        cell_table = cell_table.copy()
        cell_table["Cluster_ID"] = np.nan
        cell_table["OverlapFrac_N_in_C"] = 0.0
        return cell_table, [("no_overlap_anywhere", None)]

    # --- Schritt 2: kompakte IDs und Overlap-Matrix ---
    nuc_ids, n_inv = np.unique(n, return_inverse=True)
    clu_ids, c_inv = np.unique(c, return_inverse=True)
    K, L = len(nuc_ids), len(clu_ids)
    print(f"📊 Overlap-Tabelle: Nuklei={K}, Cluster={L} (vektorisiert)")

    overlap_counts = np.bincount(n_inv * L + c_inv, minlength=K * L).reshape(K, L)
    nuc_sizes = np.bincount(n_inv, minlength=K)

    with np.errstate(divide="ignore", invalid="ignore"):
        score = overlap_counts / np.maximum(1, nuc_sizes[:, None])

    # --- Schritt 3: pro Nukleus bestes Cluster ---
    best_j_per_i = score.argmax(axis=1)
    best_val = score[np.arange(K), best_j_per_i]

    nuc_to_cluster: Dict[int, int] = {}
    nuc_to_frac: Dict[int, float] = {}
    for i in range(K):
        nid = int(nuc_ids[i])
        j = int(best_j_per_i[i])
        if best_val[i] >= float(min_frac):
            nuc_to_cluster[nid] = int(clu_ids[j])
            nuc_to_frac[nid] = float(best_val[i])

    print(f"[INFO] Zugeordnete Nuklei (>= {min_frac:.2f}): {len(nuc_to_cluster)} / {K}")

    # --- Schritt 4: Cluster-Zentroiden ---
    props = regionprops(cluster_labels.astype(np.int32))
    clu_centroids_vox = {
        p.label: np.array(p.centroid, dtype=float)   # [z,y,x]
        for p in props if p.label != 0
    }
    clu_centroids_um = {
        cid: np.array([v[0] * dz, v[1] * dy, v[2] * dx], dtype=float)
        for cid, v in clu_centroids_vox.items()
    }

    # --- Winkelhelper ---
    def _angle_deg_2d(v1_zyx, v2_zyx):
        """
        2D-Winkel in der YX-Ebene.
        Eingabe: [z,y,x] in Pixel.
        """
        v1 = np.asarray(v1_zyx, float)
        v2 = np.asarray(v2_zyx, float)

        v1 = np.array([v1[1], v1[2]])  # y,x
        v2 = np.array([v2[1], v2[2]])  # y,x

        n1 = np.linalg.norm(v1)
        n2 = np.linalg.norm(v2)

        if n1 == 0 or n2 == 0:
            return np.nan

        cosang = np.clip(np.dot(v1, v2) / (n1 * n2), -1.0, 1.0)
        return float(np.degrees(np.arccos(cosang)))


    def _angle_deg_3d(v1_zyx, v2_zyx, voxel_size_um):
        """
        3D-Winkel unter Berücksichtigung anisotroper Voxelgröße.
        """
        dz, dy, dx = voxel_size_um

        v1 = np.asarray(v1_zyx, float)
        v2 = np.asarray(v2_zyx, float)

        # Umrechnung Pixel → µm
        v1_um = np.array([v1[0]*dz, v1[1]*dy, v1[2]*dx])
        v2_um = np.array([v2[0]*dz, v2[1]*dy, v2[2]*dx])

        n1 = np.linalg.norm(v1_um)
        n2 = np.linalg.norm(v2_um)

        if n1 == 0 or n2 == 0:
            return np.nan

        cosang = np.clip(np.dot(v1_um, v2_um) / (n1 * n2), -1.0, 1.0)

        return float(np.degrees(np.arccos(cosang)))
    
    # --- Schritt 5: Tabelle erweitern ---
    cell_table = cell_table.copy()
    error_log: List[tuple] = []

    new_cols_defaults = {
        "Cluster_ID": np.nan,
        "OverlapFrac_N_in_C": 0.0,
        "Cluster_Centroid_xyz": None,
        "Cluster_Centroid_um_xyz": None,
        "Radial_Vector_xyz": None,
        "Radial_Vector_um_xyz": None,
        "Angle_deg": np.nan,
        "Angle_Mode": "2d",
    }
    for col, default in new_cols_defaults.items():
        if col not in cell_table.columns:
            cell_table[col] = default

    if "Nucleus_ID" not in cell_table.columns:
        raise ValueError("cell_table muss eine Spalte 'Nucleus_ID' enthalten.")

    id_to_idx = {
        int(nid): idx for idx, nid in enumerate(cell_table["Nucleus_ID"].astype(int).values)
    }

    has_new_nuc_centroid = "Nucleus_Centroid_xyz" in cell_table.columns
    has_old_nuc_centroid = all(
        col in cell_table.columns
        for col in ["Nucleus_Centroid_z", "Nucleus_Centroid_y", "Nucleus_Centroid_x"]
    )

    has_new_pol = "Polarization_Vector_xyz" in cell_table.columns
    has_old_pol = all(
        col in cell_table.columns
        for col in ["Polarization_Vector_z", "Polarization_Vector_y", "Polarization_Vector_x"]
    )

    if not (has_new_nuc_centroid or has_old_nuc_centroid):
        raise ValueError(
            "cell_table braucht entweder 'Nucleus_Centroid_xyz' oder "
            "'Nucleus_Centroid_z/y/x'."
        )

    for nid in nuc_ids:
        nid = int(nid)

        if nid not in id_to_idx:
            error_log.append(("missing_row_for_nucleus", nid))
            continue

        idx = id_to_idx[nid]

        cid = nuc_to_cluster.get(nid, None)
        if cid is None:
            continue

        frac = nuc_to_frac.get(nid, 0.0)

        cvox = clu_centroids_vox.get(cid, None)   # [z,y,x]
        if cvox is None:
            error_log.append(("missing_cluster_centroid", cid))
            continue

        cum = clu_centroids_um[cid]               # [z_um,y_um,x_um]

        # --- Nucleus-Centroid aus Tabelle lesen ---
        if has_new_nuc_centroid:
            nuc_centroid = _parse_xyz_cell_to_zyx(cell_table.at[idx, "Nucleus_Centroid_xyz"])
        else:
            nz = cell_table.at[idx, "Nucleus_Centroid_z"]
            ny = cell_table.at[idx, "Nucleus_Centroid_y"]
            nx = cell_table.at[idx, "Nucleus_Centroid_x"]
            nuc_centroid = np.array([nz, ny, nx], dtype=float)

        radial_vox = cvox - nuc_centroid
        radial_um = np.array(
            [radial_vox[0] * dz, radial_vox[1] * dy, radial_vox[2] * dx],
            dtype=float
        )

        # --- Polarization-Vector aus Tabelle lesen ---
        if has_new_pol:
            pol_vox = _parse_xyz_cell_to_zyx(cell_table.at[idx, "Polarization_Vector_xyz"])
        elif has_old_pol:
            pz = cell_table.at[idx, "Polarization_Vector_z"]
            py = cell_table.at[idx, "Polarization_Vector_y"]
            px = cell_table.at[idx, "Polarization_Vector_x"]
            pol_vox = np.array([pz, py, px], dtype=float)
        else:
            pol_vox = np.array([np.nan, np.nan, np.nan], dtype=float)

        angle_2d = _angle_deg_2d(pol_vox, radial_vox)
        angle_3d = _angle_deg_3d(pol_vox, radial_vox, voxel_size_um)

        # --- Tabelle füllen ---
        cell_table.at[idx, "Cluster_ID"] = int(cid)
        cell_table.at[idx, "OverlapFrac_N_in_C"] = frac

        cell_table.at[idx, "Cluster_Centroid_xyz"] = _zyx_to_xyz_list(cvox)
        cell_table.at[idx, "Cluster_Centroid_um_xyz"] = _zyx_to_xyz_list(cum)

        cell_table.at[idx, "Radial_Vector_xyz"] = _zyx_to_xyz_list(radial_vox)
        cell_table.at[idx, "Radial_Vector_um_xyz"] = _zyx_to_xyz_list(radial_um)

        cell_table.at[idx, "Angle_deg_2D"] = float(angle_2d)
        cell_table.at[idx, "Angle_deg_3D"] = float(angle_3d)

        cell_table.at[idx, "Angle_Mode_2D"] = "yx"
        cell_table.at[idx, "Angle_Mode_3D"] = "zyx_um"

    # --- Debug-Heatmap ---
    if debug:
        outdir = "."
        if excel_path is not None:
            outdir = os.path.dirname(excel_path) or "."
        os.makedirs(outdir, exist_ok=True)

        fig, ax = plt.subplots(figsize=(10, 8))
        im = ax.imshow(score, vmin=0, vmax=1)
        ax.set_title("OverlapFrac: Nuklei × Cluster  (|N∩C| / |N|)")
        ax.set_xlabel("Cluster (Matrix-Index)")
        ax.set_ylabel("Nuklei (Matrix-Index)")
        plt.colorbar(im, ax=ax, label="OverlapFrac")
        plt.tight_layout()
        figpath = os.path.join(outdir, "cluster_overlapfrac_matrix.png")
        print(f"[DEBUG] Erstelle OverlapFrac-Heatmap: {figpath}")
        plt.savefig(figpath, dpi=300)
        plt.close(fig)
        print(f"[DEBUG] OverlapFrac-Heatmap gespeichert: {figpath}")

    # --- Excel export ---
    if excel_path is not None:
        os.makedirs(os.path.dirname(excel_path) or ".", exist_ok=True)
        cell_table.to_excel(excel_path, index=False)
        print(f"[INFO] Cluster-annotierte Zelltabelle gespeichert nach: {excel_path}")

    return cell_table, error_log




# ============================================================
# Pipeline-Step: Integration in deine neue Architektur
# ============================================================

@dataclass
class BuildClusterAssignmentStep:
    """
    Pipeline-Step für die neue Architektur:
    - lädt Nuklei-Labels und Cluster-Labels,
    - liest Cell-Objekte aus ctx.data,
    - ruft generate_clusters_fast auf,
    - speichert Excel + Pickle,
    - legt Rows + Error-Log in ctx.data ab.

    Erwartet:
    - nuclei_labels (als Maske) und cluster_labels bereits berechnet.
      > Nuclei laden wir aus MASK_DIRS["nuclei"] (oder ähnlichem Namen).
      > Cluster laden wir aus einem Registry-Eintrag (z.B. 'cluster_mask_dir').
    - eine Liste von Cell-Objekten in ctx.data (z.B. unter Keys.CELLS oder "cells").
    - voxel_size_um in METADATA oder config["voxel_size"].

    Du kannst die Keys unten ggf. an deine tatsächlichen Namen anpassen.
    """

    name: str = "build_cluster_assignment"

    # konservativ, damit der Orchestrator nicht ausrastet, falls Keys fehlen
    requires = {Keys.CONFIG, Keys.CELL_TABLE}
    produces = {Keys.CLUSTER_TABLE}   # du kannst hier später Keys für Registry-Outputs eintragen

    nuclei_mask_key: str = "nuclei"      # wie in MASK_DIRS benannt
    min_frac: float = 0.8
    debug: bool = True
    excel: bool = True

    # Optional: Name, unter dem wir die Nuclei-Maske in MASK_DIRS suchen
    nuclei_mask_key: str = "nuclei"


    def run(self, ctx: RunContext) -> None:
        logger = getattr(ctx, "logger", None)

        if logger:
            logger.info(f"[{self.name}] Starte Cluster-Zuordnung (generate_clusters_fast).")

        voxel_size_um = ctx.registry.latest(Keys.METADATA).get("voxel_size_um", (1.0, 1.0, 1.0))
        
        ### Lade Nuklei-Maske ###
        mask_paths = ctx.registry.latest(Keys.MASK_DIRS) or {}
        if logger:
            logger.info(f"[{self.name}] Verfügbare Masken: {mask_paths}")
        
        nuclei_labels = tiff.imread(str(mask_paths["nuclei"]))
        
        ### Lade Cluster-Maske ###
        cluster_path = ctx.registry.latest(Keys.CLUSTER_MASK_PATH)  
        cluster_labels = tiff.imread(cluster_path).astype(np.int32)
        
        # cell_table aus ctx.registry holen
        cell_table_path = ctx.registry.latest(Keys.CELL_TABLE)

        cell_table: pd.DataFrame = pd.read_excel(cell_table_path)
        if cell_table is None:
            raise RuntimeError(f"[{self.name}] Keine cell_table in ctx.data[Keys.PATCHED_CELL_TABLE] gefunden.")


        # Output-Pfade
        reg = ctx.registry
        base_name = None
        try:
            base_name = reg.latest(Keys.BASE_NAME)
        except Exception:
            src = ctx.config.get("source_image", "")
            base_name = Path(src).stem if src else "cells"

        cache_dir = Path(ctx.config.get("cluster_cache", ctx.workdir / "clusters"))
        cache_dir.mkdir(parents=True, exist_ok=True)
        excel_path = cache_dir / f"{base_name}_cells_with_clusters.xlsx" if self.excel else None

        # Kernfunktion aufrufen
        updated_table, error_log = assign_clusters_to_cell_table(
            nuclei_labels=nuclei_labels,
            cluster_labels=cluster_labels,
            cell_table=cell_table,
            voxel_size_um=voxel_size_um,
            min_frac=self.min_frac,
            debug=self.debug,
            excel_path=str(excel_path) if excel_path is not None else None,
        )

        # erweitertes cell_table als Excel speichern
        save_dir = ctx.workdir / "cells_matching"
        os.makedirs(save_dir, exist_ok=True)
        base_name = ctx.registry.latest(Keys.BASE_NAME) or "cells"
        save_path = save_dir / f"{base_name}_cluster_table.xlsx"
        updated_table.to_excel(save_path, index=False)

        ctx.registry.put(Keys.CLUSTER_TABLE, save_path)

        if logger:
            logger.info(f"[{self.name}] Erweiterte cell_table gespeichert nach: {save_path}")
            logger.info(f"[{self.name}] Cluster-Zuordnung abgeschlossen. Fehler: {error_log}")