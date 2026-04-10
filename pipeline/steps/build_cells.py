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
from core.registry import Keys
from core.context import RunContext
from scipy import ndimage as ndi
from skimage.measure import marching_cubes, mesh_surface_area
from typing import Tuple, Iterable

try:
    from tqdm import tqdm
except ImportError:
    # Fallback, falls tqdm nicht installiert ist
    def tqdm(x, **kwargs):
        return x
    

def matching(
    mask_paths: Dict[str, str],
    iou_thresh: float = 0.1,
    dist_thresh: float = 80.0,
) -> Dict[str, Any]:
    """
    Führt ein Matching zwischen Nucleus-Labels und Cytoplasma-Labels durch.

    Ablauf
    ------
    1. Lade Nuclei- und Cytoplasma-Labelmasken.
    2. Berechne voxelweisen Overlap zwischen Nucleus- und Cytoplasma-Objekten.
    3. Führe Hungarian-Matching auf Basis der IoU-Matrix durch.
    4. Weise verbleibende ungematchte Cytoplasma-Objekte per Zentroid-Distanz
       dem nächstgelegenen Nucleus zu (falls innerhalb dist_thresh).
    5. Gib eine schlanke Mapping-Struktur zurück.

    Parameters
    ----------
    mask_paths : dict
        Erwartet mindestens:
        - mask_paths["nuclei"]     : Pfad zur Nuclei-Labelmaske
        - mask_paths["cytoplasm"]  : Pfad zur Cytoplasma-Labelmaske

    iou_thresh : float, default=0.1
        Minimaler IoU-Wert, ab dem ein Hungarian-Match akzeptiert wird.

    dist_thresh : float, default=80.0
        Maximaler euklidischer Abstand der Zentroiden für den Distanz-Fallback
        in Voxelkoordinaten.

    Returns
    -------
    mapping : dict
        Struktur der Form:
        {
            "all_nucleus_ids": [1, 2, 3],
            "nucleus_to_cytoplasm": {1: [12], 2: [47, 51], 3: [83]},
            "matched_cytoplasm_ids": [12, 47, 51, 83],
            "error_log": [...],
        }
    """
    # ------------------------------------------------------------------
    # 1) Masken laden
    # ------------------------------------------------------------------
    masks = mask_paths
    nuclei_labels = tifffile.imread(str(masks["nuclei"]))
    cytoplasm_labels = tifffile.imread(str(masks["cytoplasm"]))

    if nuclei_labels is None or cytoplasm_labels is None:
        raise ValueError("Nuclei- oder Cytoplasma-Maske konnte nicht geladen werden.")

    if nuclei_labels.shape != cytoplasm_labels.shape:
        raise ValueError(
            f"Nuclei- und Cytoplasma-Maske haben unterschiedliche Shapes: "
            f"{nuclei_labels.shape} vs {cytoplasm_labels.shape}"
        )

    error_log: List[Any] = []

    # ------------------------------------------------------------------
    # 2) Overlap-Tabelle aufbauen
    # ------------------------------------------------------------------
    print("📊 Berechne Overlap-Tabelle (vektorisiert)...")

    n = nuclei_labels.ravel()
    c = cytoplasm_labels.ravel()

    # Nur Voxel betrachten, in denen sowohl Nucleus als auch Cytoplasma ungleich 0 sind
    mask_valid = (n != 0) & (c != 0)
    n = n[mask_valid]
    c = c[mask_valid]

    # Falls gar kein gemeinsamer Overlap existiert
    if n.size == 0 or c.size == 0:
        print("[WARN] Kein voxelweiser Overlap zwischen Nuclei- und Cytoplasma-Maske gefunden.")

        # Trotzdem IDs separat bestimmen für Distanz-Fallback
        nuc_ids = np.unique(nuclei_labels)
        nuc_ids = nuc_ids[nuc_ids != 0]

        cyto_ids = np.unique(cytoplasm_labels)
        cyto_ids = cyto_ids[cyto_ids != 0]

        if len(nuc_ids) == 0:
            raise ValueError("Keine Nucleus-Labels > 0 in der Nuclei-Maske gefunden.")

        if len(cyto_ids) == 0:
            return {
                "all_nucleus_ids": [int(x) for x in sorted(nuc_ids.tolist())],
                "nucleus_to_cytoplasm": {},
                "matched_cytoplasm_ids": [],
                "error_log": [],
            }

        K = len(nuc_ids)
        L = len(cyto_ids)
        overlap_counts = np.zeros((K, L), dtype=np.int64)
        iou_matrix = np.zeros((K, L), dtype=np.float64)
    else:
        nuc_ids, n_inv = np.unique(n, return_inverse=True)
        cyto_ids, c_inv = np.unique(c, return_inverse=True)

        K, L = len(nuc_ids), len(cyto_ids)

        overlap_counts = np.bincount(
            n_inv * L + c_inv,
            minlength=K * L
        ).reshape(K, L)

        # Objektgrößen innerhalb der Overlap-relevanten Teilmenge
        nuc_sizes = np.bincount(n_inv, minlength=K)
        cyto_sizes = np.bincount(c_inv, minlength=L)

        # IoU-Matrix
        union = nuc_sizes[:, None] + cyto_sizes[None, :] - overlap_counts
        with np.errstate(divide="ignore", invalid="ignore"):
            iou_matrix = np.where(union > 0, overlap_counts / union, 0.0)

    # Für den Distanz-Fallback brauchen wir ALLE vorhandenen Labels > 0,
    # nicht nur die, die im Overlap vorkommen.
    all_nuc_ids = np.unique(nuclei_labels)
    all_nuc_ids = all_nuc_ids[all_nuc_ids != 0]

    all_cyto_ids = np.unique(cytoplasm_labels)
    all_cyto_ids = all_cyto_ids[all_cyto_ids != 0]

    if len(all_nuc_ids) == 0:
        raise ValueError("Keine Nucleus-Labels > 0 in der Nuclei-Maske gefunden.")

    # ------------------------------------------------------------------
    # 3) Hungarian-Matching (auf Overlap/IoU-Basis)
    # ------------------------------------------------------------------
    print("🔗 Führe Hungarian-Matching durch...")

    matched_cyto = set()
    nuc_to_cyto: dict[int, List[int]] = defaultdict(list)

    if iou_matrix.size > 0:
        row_ind, col_ind = linear_sum_assignment(-iou_matrix)

        for r, c_idx in zip(row_ind, col_ind):
            if iou_matrix[r, c_idx] >= iou_thresh:
                nuc_id = int(nuc_ids[r])
                cyto_id = int(cyto_ids[c_idx])
                nuc_to_cyto[nuc_id].append(cyto_id)
                matched_cyto.add(cyto_id)

    # ------------------------------------------------------------------
    # 4) Distanz-Fallback für nicht gematchte Cytos
    # ------------------------------------------------------------------
    print("📏 Distanz-Fallback für nicht gematchte Cytos...")

    print("    Berechne Zentroiden für Nuclei ...")
    nuc_centroids = np.array(
        [np.argwhere(nuclei_labels == nid).mean(axis=0) for nid in all_nuc_ids],
        dtype=float
    )

    print("    Berechne Zentroiden für Cytoplasma ...")
    cyto_centroids = np.array(
        [np.argwhere(cytoplasm_labels == cid).mean(axis=0) for cid in all_cyto_ids],
        dtype=float
    )

    for j, cid in enumerate(tqdm(all_cyto_ids, desc="Distanz-Fallback", unit="cyto")):
        cid = int(cid)

        if cid in matched_cyto:
            continue

        ccentroid = cyto_centroids[j]
        distances = cdist([ccentroid], nuc_centroids)[0]

        min_idx = int(np.argmin(distances))
        min_dist = float(distances[min_idx])

        if min_dist <= dist_thresh:
            nuc_id = int(all_nuc_ids[min_idx])
            nuc_to_cyto[nuc_id].append(cid)
            matched_cyto.add(cid)
        else:
            error_log.append(("cyto_without_nucleus", cid))

    # ------------------------------------------------------------------
    # 5) Ausgabe strukturieren
    # ------------------------------------------------------------------
    all_nucleus_ids = sorted(int(nid) for nid in all_nuc_ids)

    nucleus_to_cytoplasm = {
        int(nid): sorted(int(cid) for cid in cyto_list)
        for nid, cyto_list in sorted(nuc_to_cyto.items(), key=lambda x: x[0])
    }

    matched_cytoplasm_ids = sorted(int(cid) for cid in matched_cyto)

    mapping = {
        "all_nucleus_ids": all_nucleus_ids,
        "nucleus_to_cytoplasm": nucleus_to_cytoplasm,
        "matched_cytoplasm_ids": matched_cytoplasm_ids,
        "error_log": error_log,
    }

    return mapping


def relabel_cytoplasm_mask_from_mapping(
    mapping: Dict[str, Any],
    mask_paths: Dict[str, str],
) -> np.ndarray:
    """
    Relabelt die Cytoplasma-Maske anhand eines bestehenden Nucleus->Cytoplasma-Mappings.

    Ziel:
    - jedes gematchte Cytoplasma-Label erhält als neuen Labelwert die zugehörige Nucleus-ID
    - mehrere Cytoplasma-Labels, die demselben Nucleus zugeordnet sind, erhalten dieselbe Nucleus-ID
    - alle ungematchten Cytoplasma-Labels werden zu 0 (Hintergrund)

    Parameters
    ----------
    mapping : dict
        Ausgabe der Funktion `matching(...)`, erwartet mindestens:
        {
            "nucleus_to_cytoplasm": {1: [12], 2: [47, 51], 3: [83]},
            ...
        }

    mask_paths : dict
        Erwartet mindestens:
        - mask_paths["cytoplasm"] : Pfad zur ursprünglichen Cytoplasma-Maske

    Returns
    -------
    relabeled_mask : np.ndarray
        Relabelte Cytoplasma-Maske mit:
        - 0 = Hintergrund / ungematchtes Cytoplasma
        - Nucleus_ID = neues Cytoplasma-Label
    """
    if "nucleus_to_cytoplasm" not in mapping:
        raise ValueError("mapping muss den Key 'nucleus_to_cytoplasm' enthalten.")

    if "cytoplasm" not in mask_paths:
        raise ValueError("mask_paths muss den Key 'cytoplasm' enthalten.")

    # ------------------------------------------------------------------
    # 1) Ursprüngliche Cytoplasma-Maske laden
    # ------------------------------------------------------------------
    cytoplasm_labels = tifffile.imread(str(mask_paths["cytoplasm"])).astype(np.int32)

    # ------------------------------------------------------------------
    # 2) Lookup: cyto_id -> nucleus_id aufbauen
    # ------------------------------------------------------------------
    nucleus_to_cytoplasm = mapping["nucleus_to_cytoplasm"]
    cyto_to_nuc: dict[int, int] = {}

    for nuc_id, cyto_ids in nucleus_to_cytoplasm.items():
        nuc_id = int(nuc_id)

        if cyto_ids is None:
            continue

        for cid in cyto_ids:
            cid = int(cid)

            if cid in cyto_to_nuc:
                raise ValueError(
                    f"Cytoplasma-Label {cid} wurde mehrfach unterschiedlichen Nuclei zugeordnet."
                )

            cyto_to_nuc[cid] = nuc_id

    # ------------------------------------------------------------------
    # 3) LUT bauen
    # ------------------------------------------------------------------
    max_label = int(cytoplasm_labels.max())
    lut = np.zeros(max_label + 1, dtype=np.int32)

    for cid, nid in cyto_to_nuc.items():
        if 0 <= cid <= max_label:
            lut[cid] = nid

    # ------------------------------------------------------------------
    # 4) Relabeln
    # ------------------------------------------------------------------
    relabeled_mask = lut[cytoplasm_labels]

    return relabeled_mask


def relabel_unmatched_nuclei_by_cyto_overlap(
    relabeled_cyto: np.ndarray,
    nuclei_labels: np.ndarray,
    mapping: Dict[str, Any],
    overlap_threshold: float = 0.90,
    background_label: int = 0,
) -> Tuple[np.ndarray, List[int]]:
    """
    Relabelt nicht gematchte Nucleus-Objekte anhand ihres Overlaps mit einer bereits
    auf Nucleus-IDs relabelten Cytoplasma-Maske.

    Zusätzlich wird erfasst, welche Ziel-Labels aus `relabeled_cyto` in diesem
    zweiten Matching-Schritt tatsächlich verwendet wurden.

    Idee
    ----
    Nach einem ersten Matching wurden Cytoplasma-Objekte bereits auf die Label
    der ihnen zugeordneten Nuklei umgeschrieben. Nicht gematchte Nuklei können
    nun nachträglich auf ein vorhandenes Ziel-Label gesetzt werden, falls sie
    ausreichend stark mit einer relabelten Cytoplasma-Region überlappen.

    Für jedes nicht gematchte Nucleus-Label wird:
      1. die Nukleusmaske bestimmt
      2. geprüft, welche Labels in `relabeled_cyto` innerhalb dieses Nukleus vorkommen
      3. das dominante relabelte Cytoplasma-Label bestimmt
      4. der nukleusbezogene Overlap berechnet:

             overlap_frac = |N ∩ C_target| / |N|

      5. bei overlap_frac >= overlap_threshold wird der gesamte Nukleus auf
         das Ziel-Label relabelt

    Parameters
    ----------
    relabeled_cyto : np.ndarray
        Cytoplasma-Labelmaske, in der Cytoplasma-Objekte bereits auf
        Nucleus-Labels relabelt wurden.

    nuclei_labels : np.ndarray
        Ursprüngliche Nucleus-Labelmaske.

    mapping : dict
        Mapping-Dictionary aus dem vorherigen Matching-Schritt.
        Erwartet mindestens:
            mapping["nucleus_to_cytoplasm"]

    overlap_threshold : float, default=0.90
        Minimaler nukleusbezogener Overlap, ab dem ein nicht gematchter Nukleus
        auf das dominante relabelte Cytoplasma-Label gesetzt wird.

    background_label : int, default=0
        Hintergrundlabel in den Masken.

    Returns
    -------
    relabeled_nuclei_mask : np.ndarray
        Neue Nucleus-Maske, in der nicht gematchte Nuklei ggf. auf bereits
        vorhandene Ziel-Labels umgeschrieben wurden.

    assigned_cytoplasm_labels : list[int]
        Sortierte Liste aller Ziel-Labels aus `relabeled_cyto`, die in diesem
        zweiten Schritt tatsächlich vergeben wurden.

    Raises
    ------
    ValueError
        Wenn die Masken unterschiedliche Shapes haben oder das Mapping nicht
        die erwartete Struktur enthält.
    """

    # ------------------------------------------------------------------
    # 0) Validierung
    # ------------------------------------------------------------------
    if relabeled_cyto is None or nuclei_labels is None:
        raise ValueError("relabeled_cyto und nuclei_labels dürfen nicht None sein.")

    if relabeled_cyto.shape != nuclei_labels.shape:
        raise ValueError(
            f"relabeled_cyto und nuclei_labels müssen dieselbe Shape haben: "
            f"{relabeled_cyto.shape} vs {nuclei_labels.shape}"
        )

    if "nucleus_to_cytoplasm" not in mapping:
        raise ValueError("mapping muss den Key 'nucleus_to_cytoplasm' enthalten.")

    if not (0.0 <= overlap_threshold <= 1.0):
        raise ValueError("overlap_threshold muss zwischen 0 und 1 liegen.")

    # ------------------------------------------------------------------
    # 1) Alle vorhandenen und bereits gematchten Nuklei bestimmen
    # ------------------------------------------------------------------
    all_nuc_ids = np.unique(nuclei_labels)
    all_nuc_ids = all_nuc_ids[all_nuc_ids != background_label]

    matched_nuc_ids = set(int(nid) for nid in mapping["nucleus_to_cytoplasm"].keys())
    unmatched_nuc_ids = [int(nid) for nid in all_nuc_ids if int(nid) not in matched_nuc_ids]

    # Ausgabe initial als Kopie der originalen Nukleusmaske
    relabeled_nuclei_mask = nuclei_labels.copy()

    # Hier sammeln wir die in diesem Schritt tatsächlich verwendeten Ziel-Labels
    assigned_cytoplasm_labels = set()

    # ------------------------------------------------------------------
    # 2) Nicht gematchte Nuklei gegen relabeled_cyto prüfen
    # ------------------------------------------------------------------
    for nuc_id in unmatched_nuc_ids:
        nuc_mask = (nuclei_labels == nuc_id)
        nuc_voxels = int(np.count_nonzero(nuc_mask))

        if nuc_voxels == 0:
            continue

        overlapping_labels = relabeled_cyto[nuc_mask]

        # Hintergrund ignorieren
        overlapping_labels = overlapping_labels[overlapping_labels != background_label]

        # Kein sinnvoller Overlap mit relabeltem Cytoplasma vorhanden
        if overlapping_labels.size == 0:
            continue

        # Dominantes Ziel-Label bestimmen
        target_labels, counts = np.unique(overlapping_labels, return_counts=True)
        best_idx = int(np.argmax(counts))
        target_label = int(target_labels[best_idx])
        overlap_voxels = int(counts[best_idx])

        overlap_frac = overlap_voxels / nuc_voxels

        # Wenn genügend großer nukleusbezogener Overlap vorliegt:
        # gesamten Nukleus auf target_label setzen
        if overlap_frac >= overlap_threshold:
            relabeled_nuclei_mask[nuc_mask] = target_label
            assigned_cytoplasm_labels.add(target_label)

    return relabeled_nuclei_mask, sorted(int(x) for x in assigned_cytoplasm_labels)


def _compute_volume_px(binary_mask: np.ndarray) -> int:
    """Anzahl der Voxels eines binären Objekts."""
    return int(np.count_nonzero(binary_mask))


def _compute_centroid_xyz(binary_mask: np.ndarray) -> List[float]:
    """
    Schwerpunkt eines binären 3D-Objekts als [x, y, z].
    scipy liefert (z, y, x), hier wird bewusst nach [x, y, z] umgeordnet.
    """
    if not np.any(binary_mask):
        return [np.nan, np.nan, np.nan]

    com_zyx = ndi.center_of_mass(binary_mask)
    if np.any(np.isnan(com_zyx)):
        return [np.nan, np.nan, np.nan]

    z, y, x = com_zyx
    return [float(x), float(y), float(z)]


def _compute_sphericity(
    binary_mask: np.ndarray,
    voxel_size: Tuple[float, float, float] = (1.0, 1.0, 1.0),
) -> float:
    """
    Berechnet die 3D-Spherizität eines binären Objekts:

        Psi = pi^(1/3) * (6V)^(2/3) / A

    mit
    - V = Volumen
    - A = Oberfläche

    Hinweise:
    - marching_cubes arbeitet robuster, wenn das Objekt gepaddet wird
    - voxel_size wird in (z, y, x) erwartet
    """
    if not np.any(binary_mask):
        return np.nan

    vol_vox = np.count_nonzero(binary_mask)
    if vol_vox < 4:
        # Für extrem kleine Objekte ist die Oberflächenabschätzung nicht sinnvoll
        return np.nan

    try:
        padded = np.pad(binary_mask.astype(np.uint8), pad_width=1, mode="constant", constant_values=0)

        verts, faces, _, _ = marching_cubes(
            padded,
            level=0.5,
            spacing=voxel_size,   # erwartet (z, y, x)
        )
        area = mesh_surface_area(verts, faces)

        voxel_volume = float(voxel_size[0] * voxel_size[1] * voxel_size[2])
        volume = float(vol_vox * voxel_volume)

        if area <= 0 or volume <= 0:
            return np.nan

        sphericity = (np.pi ** (1.0 / 3.0)) * ((6.0 * volume) ** (2.0 / 3.0)) / area
        return float(sphericity)

    except Exception:
        return np.nan


def build_cell_feature_table_from_masks(
    nuclei_mask: np.ndarray,
    relabeled_cytoplasm_mask: np.ndarray,
    assigned_cytoplasm_labels: Iterable[int] | None = None,
    compute_sphericity: bool = False,
    voxel_size: Tuple[float, float, float] = (1.0, 1.0, 1.0),
) -> pd.DataFrame:
    """
    Berechnet pro Zelle/Nucleus-ID eine Feature-Tabelle aus:
    - Nucleus-Maske
    - relabelter Cytoplasma-Maske

    Erwartung:
    ----------
    nuclei_mask:
        3D-Labelbild, 0 = Hintergrund, >0 = Nucleus-ID

    relabeled_cytoplasm_mask:
        3D-Labelbild, 0 = Hintergrund, >0 = Nucleus-ID
        (d.h. Cytoplasma ist bereits auf Nucleus-ID relabelt)

    assigned_cytoplasm_labels:
        Labels, die im zweiten Matching-/Relabeling-Schritt durch
        `relabel_unmatched_nuclei_by_cyto_overlap(...)` als Ziel-Labels
        verwendet wurden. Diese IDs werden in der Feature-Tabelle über eine
        zusätzliche Flag-Spalte markiert.

    voxel_size:
        Voxelgröße in Reihenfolge (z, y, x)

    Returns
    -------
    pd.DataFrame
        Eine Zeile pro Nucleus_ID mit Spalten:
        - Nucleus_ID
        - Cytoplasm_ID
        - Nucleus_Volume_um3
        - Nucleus_Sphericity
        - Nucleus_Centroid_xyz
        - Cytoplasm_Volume_um3
        - Cytoplasm_Sphericity
        - Cytoplasm_Centroid_xyz
        - Polarization_Vector_xyz
        - Matched_In_Second_Iteration
        - Cluster_ID
    """
    if nuclei_mask.shape != relabeled_cytoplasm_mask.shape:
        raise ValueError(
            f"Masken haben unterschiedliche Shapes: "
            f"{nuclei_mask.shape} vs {relabeled_cytoplasm_mask.shape}"
        )

    if nuclei_mask.ndim != 3 or relabeled_cytoplasm_mask.ndim != 3:
        raise ValueError("Beide Masken müssen 3D-Arrays sein.")

    nuclei_mask = nuclei_mask.astype(np.int32, copy=False)
    relabeled_cytoplasm_mask = relabeled_cytoplasm_mask.astype(np.int32, copy=False)

    if assigned_cytoplasm_labels is None:
        assigned_cytoplasm_labels = []

    assigned_cytoplasm_labels_set = {int(x) for x in assigned_cytoplasm_labels}

    nuc_ids = np.unique(nuclei_mask)
    nuc_ids = nuc_ids[nuc_ids != 0]

    rows = []

    voxel_volume_um3 = float(voxel_size[0] * voxel_size[1] * voxel_size[2])

    for nuc_id in nuc_ids:
        nuc_id = int(nuc_id)

        nuc_bin = (nuclei_mask == nuc_id)
        cyto_bin = (relabeled_cytoplasm_mask == nuc_id)

        # Volumina
        nuc_vol_px = _compute_volume_px(nuc_bin)
        cyto_vol_px = _compute_volume_px(cyto_bin)

        nuc_vol_um3 = float(nuc_vol_px * voxel_volume_um3)
        cyto_vol_um3 = float(cyto_vol_px * voxel_volume_um3)

        # Spherizität
        if compute_sphericity:
            nuc_sphericity = _compute_sphericity(nuc_bin, voxel_size=voxel_size)
            cyto_sphericity = _compute_sphericity(cyto_bin, voxel_size=voxel_size)
        else:
            nuc_sphericity = np.nan
            cyto_sphericity = np.nan

        # Centroids als [x, y, z]
        nuc_centroid_xyz = _compute_centroid_xyz(nuc_bin)
        cyto_centroid_xyz = _compute_centroid_xyz(cyto_bin)

        # Polarisationsvektor = cyto - nuc, ebenfalls [x, y, z]
        if (
            np.any(np.isnan(nuc_centroid_xyz)) or
            np.any(np.isnan(cyto_centroid_xyz))
        ):
            pol_vec_xyz = [np.nan, np.nan, np.nan]
        else:
            pol_vec_xyz = [
                float(cyto_centroid_xyz[0] - nuc_centroid_xyz[0]),
                float(cyto_centroid_xyz[1] - nuc_centroid_xyz[1]),
                float(cyto_centroid_xyz[2] - nuc_centroid_xyz[2]),
            ]

        matched_in_second_iteration = nuc_id in assigned_cytoplasm_labels_set

        rows.append(
            {
                "Nucleus_ID": nuc_id,
                "Cytoplasm_ID": nuc_id if cyto_vol_px > 0 else np.nan,
                "Nucleus_Volume_um3": nuc_vol_um3,
                "Nucleus_Sphericity": nuc_sphericity,
                "Nucleus_Centroid_xyz": nuc_centroid_xyz,
                "Cytoplasm_Volume_um3": cyto_vol_um3,
                "Cytoplasm_Sphericity": cyto_sphericity,
                "Cytoplasm_Centroid_xyz": cyto_centroid_xyz,
                "Polarization_Vector_xyz": pol_vec_xyz,
                "Matched_In_Second_Iteration": matched_in_second_iteration,
                "Cluster_ID": None,
            }
        )

    df = pd.DataFrame(rows)
    return df

@dataclass
class BuildCellsTableStep:
    """
    Step um Nuclei den Zellen zuzuordnen

    Ablauf: 
        1) Matching der Nuclei mit den Segmentierten Zellen über die Overlap-Regionen

    """

    name: str = "build_cells"

    requires = {Keys.CONFIG, Keys.METADATA, Keys.MASK_DIRS}
    produces = {Keys.CELL_TABLE, Keys.RELABELED_MASK_DIRS}

    #Matching-Parameter
    iou_thresh: float = 0.1
    dist_thresh: float = 80.0
    debug: bool = False

    # Optional: Parameter für die Feature-Berechnung könnten hier ergänzt werden
    compute_sphericity: bool = True

    def run(self, ctx: RunContext) -> None:
        log = getattr(ctx, "logger", None)
        if log:
            log.info(f"[{self.name}] Starte BuildCellsTableStep …")
        voxel_size_um = ctx.registry.latest(Keys.METADATA).get("voxel_size_um", (1.0, 1.0, 1.0))
        
        mask_paths = ctx.registry.latest(Keys.MASK_DIRS)

        # === 1) Mapping berechnen ===
        ctx.logger.info(f"[{self.name}] Berechne Mapping zwischen Nuclei und Cytoplasma...")
        mapping = matching(mask_paths, self.iou_thresh, self.dist_thresh)

        #   Speichern Mapping-Details
        save_dir = ctx.workdir / "cells_matching"
        os.makedirs(save_dir, exist_ok=True)

        base_name = ctx.registry.latest(Keys.BASE_NAME) or "cells"
        out_path = save_dir / f"{base_name}_matching_table.xlsx"
        df = pd.DataFrame(
        [(k, v) for k, v in mapping["nucleus_to_cytoplasm"].items()],
        columns=["Nucleus_ID", "Cytoplasm_IDs"]
        )
        df.to_excel(out_path, index=False)
        ctx.logger.info(f"[BuildCellsStep] Matching-Tabelle gespeichert: {out_path}")


        # === 2) Cytoplasma-Maske relabeln ===
        ctx.logger.info(f"[{self.name}] Relabeln der Cytoplasma-Maske basierend auf Mapping...")
        relabeled_cyto = relabel_cytoplasm_mask_from_mapping(mapping, mask_paths)

        # Relabelte Cytoplasma-Maske speichern für Debugging/Inspektion
        save_dir = ctx.workdir / "cells_matching"
        os.makedirs(save_dir, exist_ok=True)
        base_name = ctx.registry.latest(Keys.BASE_NAME) or "cells"
        out_path= save_dir / f"{base_name}_cytoplasm_relabeled_masks.tif"
        tifffile.imwrite(out_path, relabeled_cyto.astype(np.int32))
        ctx.registry.put(Keys.RELABELED_MASK_DIRS, out_path)
        ctx.logger.info(f"[{self.name}] Relabelte Cytoplasma-Maske gespeichert unter: {out_path}")

        # Optional: 3) Nicht gematchte Nuclei anhand des Overlaps mit der relabelten Cytoplasma-Maske nachträglich relabeln
        nuclei_labels =  tifffile.imread(str(mask_paths["nuclei"]))
        
        
        ctx.logger.info(f"[{self.name}] Relabeln nicht gematchter Nuclei anhand relabelter Cytoplasma-Maske...")
        relabeled_nuclei_mask, assigned_cytoplasm_labels = relabel_unmatched_nuclei_by_cyto_overlap(
            relabeled_cyto=relabeled_cyto,
            nuclei_labels=nuclei_labels,
            mapping=mapping,
            overlap_threshold=0.90,
        )
        out_path= save_dir / f"{base_name}_nuclei_relabeled_masks.tif"
        tifffile.imwrite(out_path, relabeled_nuclei_mask.astype(np.int32))
        ctx.registry.put(Keys.RELABELED_NUCLEI_MASK_PATH, out_path)
        ctx.logger.info(f"[{self.name}] Relabelte Nuclei-Maske gespeichert unter: {out_path}")

        # === 3) Feature-Tabelle bauen ===
        ctx.logger.info(f"[{self.name}] Berechne und erstelle Zell-Feature-Tabelle...")
        
        
        cell_table = build_cell_feature_table_from_masks(
            nuclei_mask=relabeled_nuclei_mask,
            relabeled_cytoplasm_mask=relabeled_cyto,
            assigned_cytoplasm_labels=assigned_cytoplasm_labels,
            compute_sphericity=self.compute_sphericity,
            voxel_size=voxel_size_um,
            )
        
        # Feature-Tabelle speichern
        base_name = ctx.registry.latest(Keys.BASE_NAME) or "cells"
        save_path: Path = save_dir / f"{base_name}_cell_table.xlsx"
        cell_table.to_excel(save_path, index=False)
        ctx.registry.put(Keys.CELL_TABLE, str(save_path))

        ctx.logger.info(f"[{self.name}] Zell-Feature-Tabelle gespeichert unter: {save_path}")