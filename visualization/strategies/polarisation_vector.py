from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Tuple, Optional

import numpy as np
import pandas as pd
import ast

from core.registry import Keys


def _load_table(path: Any) -> pd.DataFrame:
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(p)
    if p.suffix.lower() in (".xlsx", ".xls"):
        return pd.read_excel(p)
    return pd.read_csv(p)


def _parse_xyz_value(value) -> Optional[Tuple[float, float, float]]:
    """
    Erwartet Koordinaten/Vektoren im Format [x, y, z] oder "(x, y, z)"
    oder bereits als Liste/Tuple/ndarray.

    Gibt Napari-kompatibel (z, y, x) zurück.
    """
    if value is None:
        return None

    try:
        if pd.isna(value):
            return None
    except Exception:
        pass

    parsed = value

    if isinstance(value, str):
        s = value.strip()
        if not s:
            return None
        try:
            parsed = ast.literal_eval(s)
        except Exception:
            return None

    if isinstance(parsed, np.ndarray):
        parsed = parsed.tolist()

    if isinstance(parsed, (list, tuple)) and len(parsed) == 3:
        try:
            x = float(parsed[0])
            y = float(parsed[1])
            z = float(parsed[2])
            return (z, y, x)   # Napari erwartet Z,Y,X
        except Exception:
            return None

    return None


def _read_zyx_array(
    df: pd.DataFrame,
    xyz_col: Optional[str] = None,
    zyx_cols: Optional[Tuple[str, str, str]] = None,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Liest entweder:
    - eine einzelne Spalte mit [x,y,z] -> konvertiert nach (z,y,x)
    - oder drei getrennte Spalten, die bereits (z,y,x) enthalten

    Rückgabe:
    - arr  : ndarray (N,3)
    - good : bool-Maske bezogen auf df.index
    """
    if xyz_col is not None:
        if xyz_col not in df.columns:
            return np.zeros((0, 3), dtype=float), np.zeros((len(df),), dtype=bool)

        parsed = df[xyz_col].apply(_parse_xyz_value)
        good = parsed.notna().to_numpy()

        if good.sum() == 0:
            return np.zeros((0, 3), dtype=float), good

        arr = np.array([parsed.iloc[i] for i in range(len(parsed)) if good[i]], dtype=float)
        return arr, good

    if zyx_cols is not None:
        for c in zyx_cols:
            if c not in df.columns:
                return np.zeros((0, 3), dtype=float), np.zeros((len(df),), dtype=bool)

        arr = df.loc[:, list(zyx_cols)].to_numpy(dtype=float)
        good = np.isfinite(arr).all(axis=1)
        arr = arr[good]
        return arr, good

    return np.zeros((0, 3), dtype=float), np.zeros((len(df),), dtype=bool)


@dataclass
class PolarizationVectorStrategy:
    """
    Visualisiert Polarisationsvektoren als Napari Vectors layer.

    Wichtig (Napari-kompatibel):
    - Wir geben Pixelkoordinaten (Z,Y,X) an Napari.
    - Voxelgröße wird als layer.scale gesetzt (wie bei RadialVectorStrategy).
    """

    cell_table_key: Any = Keys.CELL_TABLE

    anchor_xyz_col: str = "Nucleus_Centroid_xyz"
    vector_xyz_col: str = "Polarization_Vector_xyz"

    anchor_cols: Tuple[str, str, str] = ("Nucleus_Centroid_z", "Nucleus_Centroid_y", "Nucleus_Centroid_x")
    vector_cols: Tuple[str, str, str] = ("Polarization_Vector_z", "Polarization_Vector_y", "Polarization_Vector_x")
    
    valid_col: Optional[str] = "Valid"
    only_valid: bool = False

    layer_name: str = "Polarization vectors"
    vec_length_px: Optional[float] = None  # None = nutze Vektor wie gespeichert; sonst konstante Länge in Pixeln
    min_norm_px: float = 1e-6

    update_mode: str = "update"
    allow_steps: Tuple[str, ...] = ("build_cells", "build_clusters", "build_cluster_assignment")

    def visualize(self, viewer, ctx):
        step = getattr(ctx, "last_step_name", None)
        if step not in self.allow_steps:
            return

        # table path
        table_path = None
        try:
            table_path = ctx.registry.latest(self.cell_table_key)
        except Exception:
            pass
        if table_path is None:
            table_path = getattr(ctx, "data", {}).get(self.cell_table_key, None)

        if table_path is None:
            ctx.logger.info("[PolarizationVector] Keine Cell-Table gefunden.")
            return

        # load table
        try:
            df = _load_table(table_path)
        except Exception as e:
            ctx.logger.warning(f"[PolarizationVector] Konnte Tabelle nicht laden ({table_path}): {e}")
            return
        if len(df) == 0:
            return

        # voxel scale
        meta = ctx.registry.latest(Keys.METADATA) or {}
        voxel = tuple(meta.get("voxel_size_um", meta.get("voxel_size", (1.0, 1.0, 1.0))))
        voxel = np.asarray(voxel, dtype=float)

        # check columns (neues Format bevorzugt, altes als Fallback)
        has_anchor_xyz = self.anchor_xyz_col in df.columns
        has_vector_xyz = self.vector_xyz_col in df.columns

        has_anchor_cols = all(c in df.columns for c in self.anchor_cols)
        has_vector_cols = all(c in df.columns for c in self.vector_cols)

        if not (has_anchor_xyz or has_anchor_cols):
            ctx.logger.warning(
                f"[PolarizationVector] Fehlende Anchor-Spalten. "
                f"Erwartet entweder '{self.anchor_xyz_col}' oder {list(self.anchor_cols)}"
            )
            return

        if not (has_vector_xyz or has_vector_cols):
            ctx.logger.warning(
                f"[PolarizationVector] Fehlende Vektor-Spalten. "
                f"Erwartet entweder '{self.vector_xyz_col}' oder {list(self.vector_cols)}"
        )
            return

        # valid filter
        if self.valid_col and self.only_valid and self.valid_col in df.columns:
            df = df[df[self.valid_col].astype(bool)]
            if len(df) == 0:
                return

        # read pixel coords
        if has_anchor_xyz:
            anchor_px, good_anchor = _read_zyx_array(df, xyz_col=self.anchor_xyz_col)
        else:
            anchor_px, good_anchor = _read_zyx_array(df, zyx_cols=self.anchor_cols)

        if has_vector_xyz:
            vec_px, good_vec = _read_zyx_array(df, xyz_col=self.vector_xyz_col)
        else:
            vec_px, good_vec = _read_zyx_array(df, zyx_cols=self.vector_cols)

        good = good_anchor & good_vec
        if good.sum() == 0:
            return

        # beide Arrays auf dieselben Zeilen einschränken
        if has_anchor_xyz:
            parsed_anchor = df.loc[good, self.anchor_xyz_col].apply(_parse_xyz_value)
            anchor_px = np.array(parsed_anchor.to_list(), dtype=float)
        else:
            anchor_px = df.loc[good, list(self.anchor_cols)].to_numpy(dtype=float)

        if has_vector_xyz:
            parsed_vec = df.loc[good, self.vector_xyz_col].apply(_parse_xyz_value)
            vec_px = np.array(parsed_vec.to_list(), dtype=float)
        else:
            vec_px = df.loc[good, list(self.vector_cols)].to_numpy(dtype=float)

        if anchor_px.shape[0] == 0:
            return

        norms = np.linalg.norm(vec_px, axis=1)
        keep = norms > float(self.min_norm_px)
        anchor_px = anchor_px[keep]
        vec_px = vec_px[keep]
        norms = norms[keep]
        if anchor_px.shape[0] == 0:
            return

        # optional: constant display length in pixel units
        if self.vec_length_px is not None:
            vec_dir = vec_px / norms[:, None]
            vec_px = vec_dir * float(self.vec_length_px)

        vectors = np.stack([anchor_px, vec_px], axis=1).astype(float)  # (N,2,3)

        # upsert
        if self.layer_name in viewer.layers and self.update_mode == "update":
            lyr = viewer.layers[self.layer_name]
            lyr.data = vectors
            lyr.scale = voxel
        else:
            if self.layer_name in viewer.layers:
                viewer.layers.remove(self.layer_name)
            lyr = viewer.add_vectors(
                vectors,
                name=self.layer_name,
                edge_width=1.5,
                opacity=0.9,
                scale=voxel,
            )

        # optional: make as lines
        try:
            lyr.arrow_style = "line"
        except Exception:
            pass

        ctx.logger.info(f"[PolarizationVector] Layer '{self.layer_name}' ({len(vectors)} Vektoren).")