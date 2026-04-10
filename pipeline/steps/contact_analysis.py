
from __future__ import annotations

import numpy as np
import tifffile as tiff
import pandas as pd

from typing import Tuple, List, Dict
from scipy.ndimage import binary_dilation
from pathlib import Path
from dataclasses import dataclass
from core.context import RunContext
from core.registry import Keys
from visualization.strategies import lumen_mask
from typing import Sequence
from typing import Union
from skimage.measure import marching_cubes, mesh_surface_area



def build_combined_mask(
    cytoplasm_mask: np.ndarray,
    lumen_mask: np.ndarray,
    lumen_code: int = -1,
) -> np.ndarray:
    """
    Kombiniert Cytoplasma-Labelbild und Lumen-Maske zu einer gemeinsamen Zustandsmatrix.

    Prioritätsregeln:
    1. Cytoplasma (label > 0) bleibt unverändert
    2. Lumen wird mit lumen_code kodiert
    3. Rest bleibt Background = 0

    Parameters
    ----------
    cytoplasm_mask : np.ndarray
        3D Labelbild der Zellen (0 = Hintergrund)
    lumen_mask : np.ndarray
        3D binäre oder gelabelte Lumenmaske
    lumen_code : int
        Codewert für Lumen (Default = -1)

    Returns
    -------
    combined_mask : np.ndarray
        3D Zustandsmatrix:
        >0 = Zell-ID
        lumen_code = Lumen
        0 = Background
    """

    if cytoplasm_mask.shape != lumen_mask.shape:
        raise ValueError("cytoplasm_mask und lumen_mask müssen die gleiche Shape haben")

    if cytoplasm_mask.ndim != 3:
        raise ValueError("Masken müssen 3D Arrays sein")

    # Kopie der Zelllabels erstellen
    combined_mask = cytoplasm_mask.copy()

    # Lumen nur dort setzen wo keine Zelle ist
    lumen_voxels = (lumen_mask > 0) & (combined_mask == 0)

    combined_mask[lumen_voxels] = lumen_code

    return combined_mask

def fill_lumen_gaps(
    combined_mask: np.ndarray,
    lumen_code: int = -1,
    background_code: int = 0,
    radius_pixels: int = 3,
) -> np.ndarray:
    """
    Füllt kleine Background-Gaps um das Lumen herum.

    Alle Background-Voxel (0), die sich innerhalb eines gegebenen Pixelradius
    zum Lumen befinden, werden zu Lumen konvertiert.

    Parameter
    ----------
    combined_mask : np.ndarray
        3D Zustandsmatrix:
            >0  = Zell-ID
            -1  = Lumen
            0   = Background
    lumen_code : int
        Wert der das Lumen repräsentiert (default = -1)
    background_code : int
        Wert für Background (default = 0)
    radius_pixels : int
        Pixelradius für die Lumen-Expansion

    Returns
    -------
    refined_mask : np.ndarray
        Kombinierte Maske mit aufgefülltem Lumen
    """

    if combined_mask.ndim != 3:
        raise ValueError("combined_mask muss ein 3D Array sein")

    refined_mask = combined_mask.copy()

    # Lumen als binäre Maske
    lumen = combined_mask == lumen_code

    # Struktur-Element für Dilatation
    structure = np.ones((2 * radius_pixels + 1,) * 3, dtype=bool)

    # Dilatation des Lumens
    lumen_dilated = binary_dilation(lumen, structure=structure)

    # Kandidaten: nur Background
    fill_voxels = lumen_dilated & (combined_mask == background_code)

    # Diese Voxels zu Lumen konvertieren
    refined_mask[fill_voxels] = lumen_code

    return refined_mask

def compute_contact_adjacency_matrix(
    combined_mask: np.ndarray,
    voxel_size_um: Tuple[float, float, float],
    lumen_code: int = -1,
    background_code: int = 0,
    include_lumen: bool = True,
    include_background: bool = True,
) -> Tuple[np.ndarray, List[int]]:
    """
    Berechnet eine Adjacency-Matrix der Kontaktflächen aus einer kombinierten 3D-Zustandsmaske.

    Kodierung der combined_mask:
        > 0  : Zell-IDs
        -1   : Lumen (default)
         0   : Background/Exterior (default)

    Die Kontaktflächen werden über face-sharing Nachbarschaften (6-neighborhood)
    bestimmt und anisotropiekorrekt in µm² berechnet.

    Parameters
    ----------
    combined_mask : np.ndarray
        3D Array (Z, Y, X) mit kombinierter Zustandskodierung.
    voxel_size_um : tuple of float
        Voxelgröße als (dz, dy, dx) in µm.
    lumen_code : int
        Codewert des Lumens.
    background_code : int
        Codewert des Backgrounds.
    include_lumen : bool
        Falls True, wird Lumen als Knoten in die Matrix aufgenommen.
    include_background : bool
        Falls True, wird Background als Knoten in die Matrix aufgenommen.

    Returns
    -------
    adjacency_matrix : np.ndarray
        Symmetrische Matrix der Kontaktflächen in µm².
    labels_order : list of int
        Reihenfolge der Objektlabels, passend zu Zeilen/Spalten der Matrix.

    Notes
    -----
    - Es werden nur Face-Kontakte gezählt, keine Edge- oder Corner-Kontakte.
    - Kontakte eines Objekts mit sich selbst werden ignoriert.
    """

    if combined_mask.ndim != 3:
        raise ValueError(f"combined_mask muss 3D sein, erhalten: {combined_mask.shape}")

    dz, dy, dx = map(float, voxel_size_um)

    # Alle Zell-IDs extrahieren
    cell_ids = np.unique(combined_mask[combined_mask > 0]).tolist()

    labels_order = list(cell_ids)

    if include_lumen and np.any(combined_mask == lumen_code):
        labels_order.append(lumen_code)

    if include_background and np.any(combined_mask == background_code):
        labels_order.append(background_code)

    if len(labels_order) == 0:
        return np.zeros((0, 0), dtype=np.float64), []

    label_to_index: Dict[int, int] = {lab: i for i, lab in enumerate(labels_order)}
    n = len(labels_order)

    adjacency_matrix = np.zeros((n, n), dtype=np.float64)

    def accumulate_contacts(a: np.ndarray, b: np.ndarray, face_area_um2: float) -> None:
        """
        Akkumuliert Kontaktflächen zwischen benachbarten Voxeln aus zwei gleich geformten Arrays.
        """
        diff = a != b
        if not np.any(diff):
            return

        la = a[diff]
        lb = b[diff]

        # Nur Kontakte zwischen berücksichtigten Klassen auswerten
        valid_a = np.isin(la, labels_order)
        valid_b = np.isin(lb, labels_order)
        valid = valid_a & valid_b

        if not np.any(valid):
            return

        la = la[valid]
        lb = lb[valid]

        # Selbstkontakte ignorieren
        nonself = la != lb
        if not np.any(nonself):
            return

        la = la[nonself]
        lb = lb[nonself]

        # Paare kanonisch sortieren, damit (i,j) und (j,i) zusammengefasst werden
        lo = np.minimum(la, lb)
        hi = np.maximum(la, lb)
        pairs = np.stack([lo, hi], axis=1)

        uniq_pairs, counts = np.unique(pairs, axis=0, return_counts=True)

        for (lab1, lab2), count in zip(uniq_pairs, counts):
            i = label_to_index[int(lab1)]
            j = label_to_index[int(lab2)]
            area = count * face_area_um2
            adjacency_matrix[i, j] += area
            adjacency_matrix[j, i] += area

    # X-Richtung: Nachbarn entlang x -> yz-Face
    a = combined_mask[:, :, :-1]
    b = combined_mask[:, :, 1:]
    accumulate_contacts(a, b, face_area_um2=dy * dz)

    # Y-Richtung: Nachbarn entlang y -> xz-Face
    a = combined_mask[:, :-1, :]
    b = combined_mask[:, 1:, :]
    accumulate_contacts(a, b, face_area_um2=dx * dz)

    # Z-Richtung: Nachbarn entlang z -> xy-Face
    a = combined_mask[:-1, :, :]
    b = combined_mask[1:, :, :]
    accumulate_contacts(a, b, face_area_um2=dx * dy)

    return adjacency_matrix, labels_order

def compute_cell_neighbor_counts(
    adj_matrix: np.ndarray,
    labels_order: Sequence[int],
) -> pd.DataFrame:
    """
    Berechnet für jede Zelle / Nucleus-ID die Anzahl an Zell-Kontaktpartnern
    aus einer Adjacency-Matrix.

    Es werden nur echte Zell-Zell-Kontakte gezählt:
    - nur Labels > 0 gelten als Zellen
    - Lumen (-1) und Background (0) werden ignoriert
    - ein Kontaktpartner zählt, wenn die Kontaktfläche > 0 ist

    Parameters
    ----------
    adj_matrix : np.ndarray
        Quadratische Adjacency-Matrix der Kontaktflächen.
    labels_order : Sequence[int]
        Reihenfolge der Labels passend zu den Zeilen/Spalten der Matrix.

    Returns
    -------
    pd.DataFrame
        Tabelle mit:
        - 'Nucleus_ID'
        - 'n_cell_neighbors'
    """

    adj_matrix = np.asarray(adj_matrix)

    if adj_matrix.ndim != 2 or adj_matrix.shape[0] != adj_matrix.shape[1]:
        raise ValueError("adj_matrix muss eine quadratische 2D-Matrix sein.")

    if adj_matrix.shape[0] != len(labels_order):
        raise ValueError(
            "Länge von labels_order muss zur Größe von adj_matrix passen."
        )

    labels_order = np.asarray(labels_order)

    # Nur echte Zelllabels berücksichtigen
    cell_mask = labels_order > 0
    cell_labels = labels_order[cell_mask]

    results = []

    for cell_label in cell_labels:
        i = int(np.where(labels_order == cell_label)[0][0])

        # Nur Kontakte zu anderen Zellen betrachten
        row = adj_matrix[i, cell_mask]

        # Eigenkontakt nicht mitzählen
        partner_labels = cell_labels.copy()
        valid_partner_mask = partner_labels != cell_label

        n_neighbors = int(np.sum(row[valid_partner_mask] > 0))

        results.append(
            {
                "Nucleus_ID": int(cell_label),
                "n_cell_neighbors": n_neighbors,
            }
        )

    return pd.DataFrame(results)

def patch_cell_table(
    cell_table: pd.DataFrame,
    df_neighbors: pd.DataFrame,
    df_cluster_geom: pd.DataFrame | None = None,
    neighbor_col: str = "n_cell_neighbors",
) -> pd.DataFrame:
    """
    Fügt die Anzahl der Zell-Kontaktpartner zu einer bestehenden Cell-Table hinzu
    und optional zusätzlich Cluster-Geometrieparameter wie Volumen und Sphärizität.

    Die Zuordnung erfolgt:
    - für Nachbarzahlen über 'Nucleus_ID'
    - für Cluster-Geometrien über 'Cluster_ID'

    Parameters
    ----------
    cell_table : pd.DataFrame
        Tabelle mit den bisher berechneten Zellparametern.
        Muss eine Spalte 'Nucleus_ID' enthalten.
        Falls df_cluster_geom übergeben wird, muss zusätzlich eine Spalte
        'Cluster_ID' enthalten sein.

    df_neighbors : pd.DataFrame
        Tabelle mit:
            'Nucleus_ID'
            neighbor_col (z. B. 'n_cell_neighbors')

    df_cluster_geom : pd.DataFrame | None, optional
        Tabelle mit Cluster-Geometrieparametern, z. B. Output von
        `compute_cluster_volume_and_sphericity`.

        Erwartete Spalten:
            'Cluster_ID'
            'Cluster_Voxels'
            'Cluster_Volume'
            'Cluster_Sphericity'

        Falls None, werden keine Cluster-Geometrieparameter ergänzt.

    neighbor_col : str
        Name der Nachbarzahl-Spalte in df_neighbors und in der Ausgabe.

    Returns
    -------
    patched_cell_table : pd.DataFrame
        Kopie der Cell-Table mit zusätzlicher Spalte für die Anzahl
        der Zell-Kontaktpartner und optional Cluster-Geometrieparametern.
    """

    if "Nucleus_ID" not in cell_table.columns:
        raise ValueError("cell_table muss eine Spalte 'Nucleus_ID' enthalten")

    if "Nucleus_ID" not in df_neighbors.columns:
        raise ValueError("df_neighbors muss eine Spalte 'Nucleus_ID' enthalten")

    if neighbor_col not in df_neighbors.columns:
        raise ValueError(f"df_neighbors muss die Spalte '{neighbor_col}' enthalten")

    # Kopie erstellen (keine Seiteneffekte)
    patched_cell_table = cell_table.copy()

    # ---------------------------------------------------------
    # 1) Nachbarzahlen über Nucleus_ID mergen
    # ---------------------------------------------------------
    patched_cell_table = patched_cell_table.merge(
        df_neighbors[["Nucleus_ID", neighbor_col]],
        on="Nucleus_ID",
        how="left",
    )

    # fehlende Werte (z.B. isolierte Zellen) als 0 setzen
    patched_cell_table[neighbor_col] = (
        patched_cell_table[neighbor_col].fillna(0).astype(int)
    )

    # ---------------------------------------------------------
    # 2) Optional: Cluster-Geometrie über Cluster_ID mergen
    # ---------------------------------------------------------
    if df_cluster_geom is not None:
        required_cluster_cols = [
            "Cluster_ID",
            "Cluster_Voxels",
            "Cluster_Volume",
            "Cluster_Sphericity",
        ]

        if "Cluster_ID" not in cell_table.columns:
            raise ValueError(
                "cell_table muss eine Spalte 'Cluster_ID' enthalten, "
                "wenn df_cluster_geom gemerged werden soll"
            )

        missing_cols = [c for c in required_cluster_cols if c not in df_cluster_geom.columns]
        if missing_cols:
            raise ValueError(
                f"df_cluster_geom fehlt/fehlen folgende Spalte(n): {missing_cols}"
            )

        patched_cell_table = patched_cell_table.merge(
            df_cluster_geom[required_cluster_cols],
            on="Cluster_ID",
            how="left",
        )

    return patched_cell_table

def relabel_refined_mask_by_cluster_overlap(
    cluster_mask_cp: np.ndarray,
    refined_combined_mask: np.ndarray,
    overlap_threshold: float = 0.90,
    background_label: int = 0,
    unmatched_value: int = 0,
    force_single_cluster_label: bool = False,
    logger=None,
) -> np.ndarray:
    """
    Relabelt alle Objekte in einer refined combined mask anhand ihrer Überlappung
    mit einer bestehenden Cellpose-Cluster-Maske.

    Optional kann über `force_single_cluster_label=True` erzwungen werden, dass
    alle Labels != background_label in `refined_combined_mask` direkt auf das
    einzige vorhandene Nicht-Hintergrund-Label in `cluster_mask_cp` gesetzt werden.

    Parameters
    ----------
    cluster_mask_cp : np.ndarray
        3D-Labelbild mit konsistenten Cluster-IDs.

    refined_combined_mask : np.ndarray
        3D-Labelbild der präziseren kombinierten Maske.

    overlap_threshold : float, default=0.90
        Mindestanteil der Überlappung für das reguläre Overlap-Relabeling.

    background_label : int, default=0
        Labelwert für Hintergrund.

    unmatched_value : int, default=0
        Wert, den Objekte erhalten, wenn kein Clusterlabel die geforderte
        Mindestüberlappung erreicht.

    force_single_cluster_label : bool, default=False
        Falls True, wird geprüft, ob in `cluster_mask_cp` genau ein einziges
        Nicht-Hintergrund-Label existiert. Wenn ja, werden alle Voxels in
        `refined_combined_mask` mit Label != background_label direkt auf dieses
        Clusterlabel gesetzt.

    logger : optional
        Optionaler Logger mit .info() / .warning().

    Returns
    -------
    relabeled_mask : np.ndarray
        Neue relabelte Maske.
    """

    if not isinstance(cluster_mask_cp, np.ndarray):
        raise TypeError(
            f"cluster_mask_cp muss ein np.ndarray sein, bekommen: {type(cluster_mask_cp)}"
        )
    if not isinstance(refined_combined_mask, np.ndarray):
        raise TypeError(
            f"refined_combined_mask muss ein np.ndarray sein, bekommen: {type(refined_combined_mask)}"
        )

    if cluster_mask_cp.ndim != 3:
        raise ValueError(
            f"cluster_mask_cp muss ein 3D-Labelbild sein, bekommen: shape={cluster_mask_cp.shape}"
        )
    if refined_combined_mask.ndim != 3:
        raise ValueError(
            f"refined_combined_mask muss ein 3D-Labelbild sein, bekommen: shape={refined_combined_mask.shape}"
        )

    if not np.issubdtype(cluster_mask_cp.dtype, np.integer):
        raise TypeError(
            f"cluster_mask_cp muss ein Integer-Labelbild sein, bekommen: dtype={cluster_mask_cp.dtype}"
        )
    if not np.issubdtype(refined_combined_mask.dtype, np.integer):
        raise TypeError(
            f"refined_combined_mask muss ein Integer-Labelbild sein, bekommen: dtype={refined_combined_mask.dtype}"
        )

    if cluster_mask_cp.shape != refined_combined_mask.shape:
        raise ValueError(
            "cluster_mask_cp und refined_combined_mask müssen dieselbe Shape haben, "
            f"bekommen: {cluster_mask_cp.shape} vs {refined_combined_mask.shape}"
        )

    if not (0.0 <= overlap_threshold <= 1.0):
        raise ValueError(
            f"overlap_threshold muss zwischen 0 und 1 liegen, bekommen: {overlap_threshold}"
        )

    # ---------------------------------------------------------------------
    # Spezialfall: Alle refined-Labels auf das einzige Clusterlabel setzen
    # ---------------------------------------------------------------------
    if force_single_cluster_label:
        cluster_labels = np.unique(cluster_mask_cp)
        cluster_labels = cluster_labels[cluster_labels != background_label]

        if cluster_labels.size != 1:
            raise ValueError(
                "force_single_cluster_label=True wurde gesetzt, aber "
                f"in cluster_mask_cp wurden {cluster_labels.size} Nicht-Hintergrund-Labels gefunden: "
                f"{cluster_labels.tolist()}"
            )

        target_label = int(cluster_labels[0])

        out = np.full(refined_combined_mask.shape, unmatched_value, dtype=cluster_mask_cp.dtype)
        valid_mask = refined_combined_mask != background_label
        out[valid_mask] = target_label

        if logger:
            n_vox = int(valid_mask.sum())
            refined_labels = np.unique(refined_combined_mask[valid_mask]) if np.any(valid_mask) else []
            logger.info(
                "[relabel_refined_mask_by_cluster_overlap] "
                f"force_single_cluster_label=True -> alle Nicht-Hintergrund-Voxels "
                f"aus refined_combined_mask wurden auf Clusterlabel {target_label} gesetzt. "
                f"Betroffene Voxels: {n_vox}. "
                f"Refined-Labels: {list(refined_labels)}"
            )

        return out

    # ---------------------------------------------------------------------
    # Standardfall: Overlap-basiertes Relabeling
    # ---------------------------------------------------------------------
    out = np.full(refined_combined_mask.shape, unmatched_value, dtype=cluster_mask_cp.dtype)

    refined_labels = np.unique(refined_combined_mask)
    refined_labels = refined_labels[refined_labels != background_label]

    n_total = len(refined_labels)
    n_mapped = 0
    n_unmatched = 0

    if logger:
        logger.info(
            f"[relabel_refined_mask_by_cluster_overlap] Starte Overlap-Relabeling "
            f"für {n_total} Labels mit overlap_threshold={overlap_threshold:.3f}"
        )

    for lbl in refined_labels:
        obj_mask = refined_combined_mask == lbl
        obj_size = int(obj_mask.sum())

        if obj_size == 0:
            continue

        overlapping_cluster_vals = cluster_mask_cp[obj_mask]

        # Hintergrund des Clusterbildes ignorieren
        overlapping_cluster_vals = overlapping_cluster_vals[
            overlapping_cluster_vals != background_label
        ]

        if overlapping_cluster_vals.size == 0:
            n_unmatched += 1
            if logger:
                logger.info(
                    f"[relabel_refined_mask_by_cluster_overlap] refined label {lbl}: "
                    f"kein überlappendes Clusterlabel != {background_label}"
                )
            continue

        candidate_labels, counts = np.unique(overlapping_cluster_vals, return_counts=True)
        best_idx = np.argmax(counts)
        best_cluster_label = int(candidate_labels[best_idx])
        best_overlap_voxels = int(counts[best_idx])

        overlap_frac = best_overlap_voxels / obj_size

        if overlap_frac >= overlap_threshold:
            out[obj_mask] = best_cluster_label
            n_mapped += 1
            if logger:
                logger.info(
                    f"[relabel_refined_mask_by_cluster_overlap] refined label {lbl} "
                    f"-> cluster label {best_cluster_label} "
                    f"(overlap={overlap_frac:.3f}, voxels={best_overlap_voxels}/{obj_size})"
                )
        else:
            n_unmatched += 1
            if logger:
                logger.info(
                    f"[relabel_refined_mask_by_cluster_overlap] refined label {lbl}: "
                    f"kein Match >= threshold. Bester Kandidat: {best_cluster_label} "
                    f"mit overlap={overlap_frac:.3f} ({best_overlap_voxels}/{obj_size})"
                )

    if logger:
        logger.info(
            f"[relabel_refined_mask_by_cluster_overlap] Fertig. "
            f"Gemappt: {n_mapped}, nicht gemappt: {n_unmatched}, gesamt: {n_total}"
        )

    return out

def _compute_sphericity(
    binary_mask: np.ndarray,
    voxel_size: Tuple[float, float, float] = (1.0, 1.0, 1.0),
) -> float:
    """
    Berechnet die 3D-Sphärizität eines binären Objekts:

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
        padded = np.pad(
            binary_mask.astype(np.uint8),
            pad_width=1,
            mode="constant",
            constant_values=0,
        )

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

def compute_cluster_volume_and_sphericity(
    relabeled_cluster_mask: np.ndarray,
    voxel_size: Tuple[float, float, float] = (1.0, 1.0, 1.0),
    background_label: int = 0,
    logger=None,
) -> pd.DataFrame:
    """
    Berechnet für jedes Cluster in einer relabelten Cluster-Maske
    das Volumen und die Sphärizität.

    Parameters
    ----------
    relabeled_cluster_mask : np.ndarray
        3D-Labelbild, z. B. Output von `relabel_refined_mask_by_cluster_overlap`.

    voxel_size : Tuple[float, float, float], default=(1.0, 1.0, 1.0)
        Voxelgröße in physikalischen Einheiten, erwartet als (z, y, x).
        Beispiel in µm: (dz, dy, dx)

    background_label : int, default=0
        Hintergrundlabel, das ignoriert werden soll.

    logger : optional
        Optionaler Logger mit .info() / .warning().

    Returns
    -------
    pd.DataFrame
        Tabelle mit einer Zeile pro Cluster und mindestens den Spalten:
        - Cluster_ID
        - Cluster_Voxels
        - Cluster_Volume
        - Cluster_Sphericity
    """
    if not isinstance(relabeled_cluster_mask, np.ndarray):
        raise TypeError(
            f"relabeled_cluster_mask muss ein np.ndarray sein, bekommen: {type(relabeled_cluster_mask)}"
        )

    if relabeled_cluster_mask.ndim != 3:
        raise ValueError(
            f"relabeled_cluster_mask muss ein 3D-Labelbild sein, bekommen: shape={relabeled_cluster_mask.shape}"
        )

    if not np.issubdtype(relabeled_cluster_mask.dtype, np.integer):
        raise TypeError(
            f"relabeled_cluster_mask muss ein Integer-Labelbild sein, bekommen: dtype={relabeled_cluster_mask.dtype}"
        )

    if len(voxel_size) != 3:
        raise ValueError(
            f"voxel_size muss ein Tupel der Länge 3 sein, bekommen: {voxel_size}"
        )

    voxel_volume = float(voxel_size[0] * voxel_size[1] * voxel_size[2])

    cluster_ids = np.unique(relabeled_cluster_mask)
    cluster_ids = cluster_ids[cluster_ids != background_label]

    results = []

    if logger:
        logger.info(
            f"[compute_cluster_volume_and_sphericity] Starte Berechnung für {len(cluster_ids)} Cluster."
        )

    for cluster_id in cluster_ids:
        binary_mask = relabeled_cluster_mask == cluster_id
        cluster_voxels = int(np.count_nonzero(binary_mask))
        cluster_volume = float(cluster_voxels * voxel_volume)
        cluster_sphericity = _compute_sphericity(
            binary_mask=binary_mask,
            voxel_size=voxel_size,
        )

        results.append(
            {
                "Cluster_ID": int(cluster_id),
                "Cluster_Voxels": cluster_voxels,
                "Cluster_Volume": cluster_volume,
                "Cluster_Sphericity": cluster_sphericity,
            }
        )

        if logger:
            logger.info(
                f"[compute_cluster_volume_and_sphericity] "
                f"Cluster {cluster_id}: voxels={cluster_voxels}, "
                f"volume={cluster_volume:.4f}, sphericity={cluster_sphericity}"
            )

    df_clusters = pd.DataFrame(results)

    if not df_clusters.empty:
        df_clusters = df_clusters.sort_values("Cluster_ID").reset_index(drop=True)

    if logger:
        logger.info(
            f"[compute_cluster_volume_and_sphericity] Fertig. "
            f"{len(df_clusters)} Cluster ausgewertet."
        )

    return df_clusters


@dataclass
class ContactAnalysisStep:
    """
    Pipeline-Step zur Kontaktanalyse zwischen Zellen und Zellen mit ECM/Lumen.

    Ablauf:
      1) Erstellen einer konsitenten (Gesamt-) Maske welche Cytoplasm-Labels (Zellen) und Lumen/ECM-Labels enthält. 
      2) Refinement der Lumen-Maske --> durch Erstellung der Lumenmaske entstehen Inkonsistenzen die im Innenraum ungelabelte Voxel erzeugen welche 
        inkorrekter Weise als Hintergrund (ECM) interpretiert werden. 
      3) Kontaktanalyse: Berechnung einer Adjacency-Matrix der Kontaktflächen zwischen Zellen und Lumen/ECM.
        (Die Funktion durchläuft das 3D-Labelvolumen entlang der drei Raumrichtungen (x, y, z) und vergleicht jeweils benachbarte Voxels, 
        um Stellen zu finden, an denen zwei unterschiedliche Labels direkt aneinandergrenzen (Face-Kontakt). 
        Für jede gefundene Grenzfläche wird, unter Berücksichtigung der Voxelgröße, die entsprechende Kontaktfläche berechnet 
        und in einer symmetrischen Adjacency-Matrix zwischen den beteiligten Objekten (Zellen, Lumen, Background) aufsummiert.)
      4) Berechnen der Anzahl an Nachbarn pro Zelle
      5) (optional) Relabeln der refined combined mask anhand der Cluster-Maske, um die Cluster-IDs in der Maske konsistent zu den IDs in der Excel-Tabelle zu machen.
      6) (optional) Berechnen von Cluster-Metriken wie Volumen und Sphärizität auf Basis der relabelten Cluster-Maske.
      7) Patchen des Cell_Tables um die Anzahl an Zell-Nachbarn und Cluster-Metriken (falls berechnet)



    Inputs:
      - LumenMaske
      - RELABELED_MASK_DIRS: muss cytoplasm enthalten (Pfad)
      - CLUSTER_MASK_PATH: Cellpose-Cluster-Labels (optional fürs Mapping, aber in deinem requires enthalten)
      - PATCHED_CELL_TABLE oder CLUSTER_TABLE: Tabelle mit Cluster_ID pro Zelle

    Outputs:
      - LUMEN_MASK_PATH: Lumen-Labels (0=bg, id=Cluster)
      - PATCHED_CELL_TABLE: Tabelle erweitert um Cluster-Lumen-Metriken
    """
    name: str = "contact_analysis"

    requires = {Keys.CONFIG, Keys.LUMEN_MASK_PATH, Keys.RELABELED_MASK_DIRS, Keys.PATCHED_CELL_TABLE, Keys.CLUSTER_MASK_PATH}
    produces = {Keys.REFINED_COMBINED_MASK_PATH, Keys.ADJ_MATRIX_PATH, Keys.PATCHED_CELL_TABLE, Keys.REFINED_CLUSTER_MASK_PATH}
    
    radius_pixels = 9

    def run(self, ctx: RunContext) -> None:


        #-- Vorbereitung Output-Pfade und Logging ---
        out_dir = Path(ctx.workdir) / "contact_analysis"
        base_name = ctx.registry.latest(Keys.BASE_NAME) or "sample"
        out_dir.mkdir(parents=True, exist_ok=True)
        
        log = getattr(ctx, "logger", None)
        if log:
            log.info(f"[{self.name}] Starte ContactAnalysisStep …")

            meta = ctx.registry.latest(Keys.METADATA) or {}
            voxel_size_um = tuple(meta.get("voxel_size_um", (1.0, 1.0, 1.0)))
            dz, dy, dx = map(float, voxel_size_um)


        # --- Cytoplasma relabeled laden ---
        cyto_path = ctx.registry.latest(Keys.RELABELED_MASK_DIRS) or {}
        if not cyto_path:
            raise RuntimeError(f"[{self.name}] Kein Pfad in Keys.RELABELED_MASK_DIRS gefunden.")

        cytoplasm_mask = tiff.imread(cyto_path).astype(np.int32)

        # --- Lumen-Maske laden ---
        lumen_path = ctx.registry.latest(Keys.LUMEN_MASK_PATH) or {}
        if not lumen_path:
            raise RuntimeError(f"[{self.name}] Kein Pfad in Keys.LUMEN_MASK_PATH gefunden.")

        lumen_mask = tiff.imread(lumen_path).astype(np.int32)


        # === 1) Konsistente Gesamtmaske erstellen ===
        # Annahme: Cytoplasm-Labels sind disjunkt zu Lumen-Labels   
        combined_mask = build_combined_mask(
            cytoplasm_mask=cytoplasm_mask,
            lumen_mask=lumen_mask
            )

        # --- Kombinierte Maske speichern ---
        combined_mask_path = out_dir / f"{base_name}_combined_mask.tif"
        tiff.imwrite(str(combined_mask_path), combined_mask.astype(np.int32))
        ctx.registry.put(Keys.COMBINED_MASK_PATH, combined_mask_path)

        # === 2) Refinement der Lumen-Maske ===
        # Problem: Lumen-Maske kann Löcher haben, die fälschlich als Hintergrund interpretiert werden. 
        # Lösung: Morphologisches Closing der Lumen-Maske, aber nur im Bereich außerhalb der Zellen (combined_mask==0).

        refined_combined_mask = fill_lumen_gaps(
            combined_mask=combined_mask,
            radius_pixels= self.radius_pixels,
        )

        # --- Kombinierte Maske speichern ---
        refined_combined_mask_path = out_dir / f"{base_name}_refined_combined_mask.tif"
        tiff.imwrite(str(refined_combined_mask_path), refined_combined_mask.astype(np.int32))
        ctx.registry.put(Keys.REFINED_COMBINED_MASK_PATH, refined_combined_mask_path)

        # === 3) Kontaktanalyse: Adjacency-Matrix der Kontaktflächen berechnen ===

        adj_matrix, labels_order = compute_contact_adjacency_matrix(
            combined_mask=refined_combined_mask,
            voxel_size_um=voxel_size_um,
            include_lumen=True,
            include_background=True,
        )

        print("Labels order:", labels_order)
        print("Adjacency matrix shape:", adj_matrix.shape)
        print(adj_matrix)

        # --- Kontaktmatrix als CSV speichern ---
        df = pd.DataFrame(adj_matrix, index=labels_order, columns=labels_order)
        adj_path = out_dir / f"{base_name}_adjacency_matrix.csv"
        df.to_csv(adj_path)
        ctx.registry.put(Keys.ADJ_MATRIX_PATH, adj_path)

        # === 4) Anzahl an Zell-Nachbarn pro Zelle berechnen ===
        df_neighbors = compute_cell_neighbor_counts(
            adj_matrix=adj_matrix,
            labels_order=labels_order,
            )
        #print(df_neighbors)
       
        # === 5) (optional) Relabeln der refined combined mask anhand der Cluster-Maske ===
        tiff_path = ctx.registry.latest(Keys.CLUSTER_MASK_PATH)
        if not tiff_path:
            raise RuntimeError(f"[{self.name}] Kein Pfad in Keys.CLUSTER_MASK_PATH gefunden.")  
        
        cluster_mask_cp = tiff.imread(tiff_path).astype(np.int32)
        
        relabeled_cluster_mask = relabel_refined_mask_by_cluster_overlap(
            cluster_mask_cp=cluster_mask_cp,
            refined_combined_mask=refined_combined_mask,
            overlap_threshold=0.40,                     
            force_single_cluster_label= False,            # da wir nur ein Cluster pro Zelle haben, können wir direkt alle refined-Labels auf das Clusterlabel setzen
            logger=log,
        )

        # --- Relabelte Maske speichern ---
        relabeled_mask_path = out_dir / f"{base_name}_relabeled_combined_mask.tif"
        tiff.imwrite(str(relabeled_mask_path), relabeled_cluster_mask.astype(np.int32))
        ctx.registry.put(Keys.REFINED_CLUSTER_MASK_PATH, relabeled_mask_path)

        # === 6) (optional) Berechnen von Cluster-Metriken wie Volumen und Sphärizität auf Basis der relabelten Cluster-Maske ===
        df_cluster_geom = compute_cluster_volume_and_sphericity(
            relabeled_cluster_mask=relabeled_cluster_mask,
            voxel_size=voxel_size_um,   # z. B. (dz, dy, dx)
            logger=log,
        )

        # === 7) Patchen der Cell-Table um die Anzahl an Zell-Nachbarn ===
        cell_table_path = ctx.registry.latest(Keys.PATCHED_CELL_TABLE)
        if not cell_table_path:
            raise RuntimeError(f"[{self.name}] Kein Pfad in Keys.PATCHED_CELL_TABLE gefunden.") 
        cell_table = pd.read_excel(cell_table_path)
        
        patched_cell_table = patch_cell_table(
            cell_table=cell_table,
            df_neighbors=df_neighbors,
            df_cluster_geom=df_cluster_geom,
            neighbor_col="n_cell_neighbors",
        )   

        # --- Gepatchte Cell-Table speichern ---
        patched_table_path = out_dir / f"{base_name}_patched_cell_table.xlsx"
        patched_cell_table.to_excel(patched_table_path, index=False)
        ctx.registry.put(Keys.PATCHED_CELL_TABLE, patched_table_path)





