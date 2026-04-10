import numpy as np
import pandas as pd
import ast
from pathlib import Path
from typing import Any, Sequence, Tuple, Optional

from core.registry import Keys
from visualization.vis_pipeline import VisualizationStrategy


def _safe_first_id(x) -> str:
    if isinstance(x, (list, tuple, np.ndarray)):
        return str(x[0]) if len(x) > 0 else ""
    if isinstance(x, str):
        try:
            v = ast.literal_eval(x)
            if isinstance(v, (list, tuple, np.ndarray)):
                return str(v[0]) if len(v) > 0 else ""
            return str(v)
        except Exception:
            return x
    return str(x)


def _parse_xyz_cell(value) -> Optional[Tuple[float, float, float]]:
    """
    Erwartet Koordinaten im Format [x, y, z] oder "(x, y, z)" oder bereits
    als Liste/Tuple/ndarray.

    Gibt für Napari die Reihenfolge (z, y, x) zurück.
    """
    if value is None:
        return None

    # NaN abfangen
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

class ShowCentroidsStrategy(VisualizationStrategy):
    """
    Visualisiert Centroids als Napari Points.

    Wichtig:
    - Wir geben Pixelkoordinaten (Z,Y,X) an Napari.
    - Voxelgröße als layer.scale setzen (wie bei RadialVectorStrategy).
    """

    show_nuclei: bool = True
    show_cytoplasm: bool = True
    point_size: float = 6.0
    only_valid: bool = True

    allow_steps: Tuple[str, ...] = ("build_cells", "build_clusters", "build_cluster_assignment")

    def visualize(self, viewer, ctx):
        step = getattr(ctx, "last_step_name", None)
        if step not in self.allow_steps:
            return

        ctx.logger.info(f"[ShowCentroids] Visualisiere Zentroiden … (step={step})")

        meta = ctx.registry.latest(Keys.METADATA) or {}
        voxel = tuple(meta.get("voxel_size_um", (1.0, 1.0, 1.0)))
        voxel = np.asarray(voxel, dtype=float)

        table_path_val = ctx.registry.latest(Keys.CELL_TABLE)
        if not table_path_val:
            ctx.logger.info("[ShowCentroids] Keine CELL_TABLE gefunden.")
            return

        table_path = Path(table_path_val)
        if not table_path.exists():
            ctx.logger.warning(f"[ShowCentroids] CELL_TABLE existiert nicht: {table_path}")
            return

        cell_table = pd.read_excel(table_path) if table_path.suffix.lower() in (".xlsx", ".xls") else pd.read_csv(table_path)
        if len(cell_table) == 0:
            return

        if self.only_valid and "Valid" in cell_table.columns:
            cell_table = cell_table[cell_table["Valid"].astype(bool)].copy()
            if len(cell_table) == 0:
                return

        # --- Cytoplasm points ---
        if self.show_cytoplasm:
            if "Cytoplasm_Centroid_xyz" in cell_table.columns:
                cyto_pts, keep = self._points_from_df(cell_table, xyz_col="Cytoplasm_Centroid_xyz")
            else:
                cyto_cols = ("Cytoplasm_Centroid_z", "Cytoplasm_Centroid_y", "Cytoplasm_Centroid_x")
                cyto_pts, keep = self._points_from_df(cell_table, cols=cyto_cols)

            if cyto_pts.size > 0:
                if "Cytoplasm_ID" in cell_table.columns:
                    labels = [str(v) for v in cell_table.loc[keep, "Cytoplasm_ID"].to_list()]
                elif "Cytoplasm_IDs" in cell_table.columns:
                    labels = [_safe_first_id(v) for v in cell_table.loc[keep, "Cytoplasm_IDs"].to_list()]
                else:
                    labels = ["" for _ in range(len(cyto_pts))]

                self._upsert_points_layer(
                    viewer=viewer,
                    name="Cytoplasm centroids",
                    points=cyto_pts,
                    text_labels=labels,
                    size=self.point_size,
                    face_color="cyan",
                    text_color="black",
                    scale=voxel,
                )

        # --- Nucleus points ---
        if self.show_nuclei:
            if "Nucleus_Centroid_xyz" in cell_table.columns:
                nuc_pts, keep = self._points_from_df(cell_table, xyz_col="Nucleus_Centroid_xyz")
            else:
                nuc_cols = ("Nucleus_Centroid_z", "Nucleus_Centroid_y", "Nucleus_Centroid_x")
                nuc_pts, keep = self._points_from_df(cell_table, cols=nuc_cols)

            if nuc_pts.size > 0:
                labels = [str(v) for v in cell_table.loc[keep, "Nucleus_ID"].to_list()] if "Nucleus_ID" in cell_table.columns else ["" for _ in range(len(nuc_pts))]
                self._upsert_points_layer(
                    viewer=viewer,
                    name="Nucleus centroids",
                    points=nuc_pts,
                    text_labels=labels,
                    size=self.point_size,
                    face_color="black",
                    text_color="yellow",
                    scale=voxel,
                )

    def _points_from_df(
        self,
        df: pd.DataFrame,
        cols: Optional[Tuple[str, str, str]] = None,
        xyz_col: Optional[str] = None,
        ) -> tuple[np.ndarray, np.ndarray]:
        """
        Liest Punktkoordinaten entweder aus
        - drei getrennten Spalten cols = (z, y, x)
        oder
        - einer einzelnen Spalte xyz_col mit Inhalt [x, y, z]

        Rückgabe:
        - pts  : ndarray (N,3) in Reihenfolge (z,y,x)
        - good : bool-Maske bezogen auf df.index
        """
        if xyz_col is not None:
            if xyz_col not in df.columns:
                return np.zeros((0, 3), dtype=float), np.zeros((len(df),), dtype=bool)

            parsed = df[xyz_col].apply(_parse_xyz_cell)
            good = parsed.notna().to_numpy()

            if good.sum() == 0:
                return np.zeros((0, 3), dtype=float), good

            pts = np.array([parsed.iloc[i] for i in range(len(parsed)) if good[i]], dtype=float)
            return pts, good

        if cols is not None:
            for c in cols:
                if c not in df.columns:
                    return np.zeros((0, 3), dtype=float), np.zeros((len(df),), dtype=bool)

            pts = df.loc[:, cols].to_numpy(dtype=float)  # erwartet bereits Z,Y,X
            good = np.isfinite(pts).all(axis=1)
            pts = pts[good]
            return pts, good

        return np.zeros((0, 3), dtype=float), np.zeros((len(df),), dtype=bool)
        

    def _upsert_points_layer(
        self,
        viewer,
        name: str,
        points: np.ndarray,
        text_labels: Sequence[str],
        size: float,
        face_color: Any,
        text_color: Any,
        scale: np.ndarray,
    ):
        if len(text_labels) != len(points):
            labels = ["" for _ in range(len(points))]
        else:
            labels = list(text_labels)

        if name in viewer.layers:
            lyr = viewer.layers[name]
            lyr.data = points
            lyr.size = size
            lyr.scale = scale
            lyr.text = {"string": labels, "size": 12, "color": text_color}
            lyr.face_color = face_color
        else:
            viewer.add_points(
                points,
                name=name,
                size=size,
                face_color=face_color,
                text={"string": labels, "size": 12, "color": text_color},
                scale=scale,
            )