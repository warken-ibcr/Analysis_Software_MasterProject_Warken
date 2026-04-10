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
    Erwartet Koordinaten im Format [x, y, z] oder "(x, y, z)"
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
class RadialVectorStrategy:
    """
    Visualisiert Radialvektoren als Napari Vectors layer.
    Die Vektoren enden im Cluster-Centroid.

    Unterstützt zwei Tabellenformate:

    Neu:
      - Nucleus_Centroid_xyz   mit [x, y, z]
      - Cluster_Centroid_xyz   mit [x, y, z]

    Alt:
      - Nucleus_Centroid_z/y/x
      - Cluster_Centroid_z/y/x
    """

    # Wo liegt die Tabelle?
    cell_table_key: Any = Keys.CLUSTER_TABLE

    # Neues Format
    nucleus_xyz_col: str = "Nucleus_Centroid_xyz"
    cluster_xyz_col: str = "Cluster_Centroid_xyz"

    # Altes Format (Fallback)
    nucleus_cols: Tuple[str, str, str] = ("Nucleus_Centroid_z", "Nucleus_Centroid_y", "Nucleus_Centroid_x")
    cluster_cols: Tuple[str, str, str] = ("Cluster_Centroid_z", "Cluster_Centroid_y", "Cluster_Centroid_x")

    # Optional filtern
    valid_col: Optional[str] = "Valid"
    only_valid: bool = False

    # Darstellung
    layer_name: str = "Radial vectors"
    min_norm_px: float = 1e-6
    update_mode: str = "replace"

    def visualize(self, viewer, ctx):
        if getattr(ctx, "last_step_name", None) != "build_cluster_assignment":
            return

        # 1) Tabelle-Pfad holen
        table_path = None
        try:
            table_path = ctx.registry.latest(self.cell_table_key)
        except Exception:
            pass
        if table_path is None:
            table_path = getattr(ctx, "data", {}).get(self.cell_table_key, None)

        if table_path is None:
            ctx.logger.info("[RadialVector] Keine Cell-Table gefunden.")
            return

        # 2) Tabelle laden
        try:
            df = _load_table(table_path)
        except Exception as e:
            ctx.logger.warning(f"[RadialVector] Konnte Tabelle nicht laden ({table_path}): {e}")
            return

        # 3) Voxelgröße holen
        meta = ctx.registry.latest(Keys.METADATA) or {}
        voxel = tuple(meta.get("voxel_size_um", meta.get("voxel_size", (1.0, 1.0, 1.0))))
        voxel = np.asarray(voxel, dtype=float)  # (z,y,x)

        # 4) Spaltencheck
        has_nucleus_xyz = self.nucleus_xyz_col in df.columns
        has_cluster_xyz = self.cluster_xyz_col in df.columns

        has_nucleus_cols = all(c in df.columns for c in self.nucleus_cols)
        has_cluster_cols = all(c in df.columns for c in self.cluster_cols)

        if not (has_nucleus_xyz or has_nucleus_cols):
            ctx.logger.warning(
                f"[RadialVector] Fehlende Nukleus-Spalten. "
                f"Erwartet entweder '{self.nucleus_xyz_col}' oder {list(self.nucleus_cols)}"
            )
            return

        if not (has_cluster_xyz or has_cluster_cols):
            ctx.logger.warning(
                f"[RadialVector] Fehlende Cluster-Spalten. "
                f"Erwartet entweder '{self.cluster_xyz_col}' oder {list(self.cluster_cols)}"
            )
            return

        # 5) Optional filtern
        if self.valid_col and self.only_valid and self.valid_col in df.columns:
            df = df[df[self.valid_col].astype(bool)]

        # 6) Start (Nukleus) & Ende (Cluster) in Pixeln
        if has_nucleus_xyz:
            start_px, good_start = _read_zyx_array(df, xyz_col=self.nucleus_xyz_col)
        else:
            start_px, good_start = _read_zyx_array(df, zyx_cols=self.nucleus_cols)

        if has_cluster_xyz:
            end_px, good_end = _read_zyx_array(df, xyz_col=self.cluster_xyz_col)
        else:
            end_px, good_end = _read_zyx_array(df, zyx_cols=self.cluster_cols)

        good = good_start & good_end
        if good.sum() == 0:
            ctx.logger.info("[RadialVector] Keine gültigen Einträge (nach NaN-Filter).")
            return

        if has_nucleus_xyz:
            parsed_start = df.loc[good, self.nucleus_xyz_col].apply(_parse_xyz_value)
            start_px = np.array(parsed_start.to_list(), dtype=float)
        else:
            start_px = df.loc[good, list(self.nucleus_cols)].to_numpy(dtype=float)

        if has_cluster_xyz:
            parsed_end = df.loc[good, self.cluster_xyz_col].apply(_parse_xyz_value)
            end_px = np.array(parsed_end.to_list(), dtype=float)
        else:
            end_px = df.loc[good, list(self.cluster_cols)].to_numpy(dtype=float)

        if start_px.shape[0] == 0:
            ctx.logger.info("[RadialVector] Keine gültigen Einträge (nach NaN-Filter).")
            return

        # 7) Vektor = Ende - Start
        vec_px = end_px - start_px
        norms = np.linalg.norm(vec_px, axis=1)
        keep = norms > float(self.min_norm_px)

        start_px = start_px[keep]
        vec_px = vec_px[keep]

        if start_px.shape[0] == 0:
            ctx.logger.info("[RadialVector] Keine gültigen Vektoren (nach Norm-Filter).")
            return

        # 8) Napari Vectors Format
        vectors = np.stack([start_px, vec_px], axis=1).astype(float)

        # 9) Layer erstellen/aktualisieren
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
                edge_color="lime",
                edge_width=1.5,
                opacity=0.9,
                scale=voxel,
            )

        try:
            lyr.arrow_style = "line"
        except Exception:
            pass

        ctx.logger.info(f"[RadialVector] Layer '{self.layer_name}' ({len(vectors)} Vektoren).")