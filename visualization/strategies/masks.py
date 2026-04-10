import numpy as np
import tifffile
from core.registry import Keys
from visualization.vis_pipeline import VisualizationStrategy


def _ensure_zyx(mask: np.ndarray, ctx, name: str) -> np.ndarray | None:
    """Return mask as labels with shape (Z,Y,X). Be strict and explicit."""
    mask = np.asarray(mask)

    if mask.ndim == 2:
        # Y,X -> Z=1,Y,X
        return mask[None, :, :]

    if mask.ndim == 3:
        # assume Z,Y,X
        return mask

    if mask.ndim == 4:
        # reduce only if singleton dim is obvious
        # common cases: (Z,1,Y,X) or (1,Z,Y,X)
        if mask.shape[1] == 1:      # (Z,1,Y,X)
            mask = mask[:, 0, :, :]
        elif mask.shape[0] == 1:    # (1,Z,Y,X)
            mask = mask[0, :, :, :]
        elif mask.shape[-1] == 1:   # (Z,Y,X,1) rare
            mask = mask[..., 0]
        else:
            ctx.logger.error(f"[SegmentationMask] {name}: 4D ohne Singleton-Dim, kann nicht sicher reduzieren: shape={mask.shape}")
            return None

        if mask.ndim == 2:
            mask = mask[None, :, :]
        if mask.ndim != 3:
            ctx.logger.error(f"[SegmentationMask] {name}: Reduktion fehlgeschlagen: ndim={mask.ndim}, shape={mask.shape}")
            return None
        return mask

    ctx.logger.error(f"[SegmentationMask] {name}: Unsupported ndim={mask.ndim}, shape={mask.shape}")
    return None


def _match_scale_to_ndim(scale, ndim: int):
    scale = tuple(scale)
    if len(scale) == ndim:
        return scale
    if len(scale) > ndim:
        return scale[-ndim:]
    return (1.0,) * (ndim - len(scale)) + scale


class SegmentationMaskStrategy(VisualizationStrategy):
    """
    Zeigt Segmentierungs-Masken pro Struktur an.
    Erwartet: Keys.MASK_DIRS in der Registry (dict name->pfad).
    """

    def visualize(self, viewer, ctx):
        if getattr(ctx, "last_step_name", None) != "segment":
            return

        meta = ctx.registry.latest(Keys.METADATA) or {}
        voxel = tuple(meta.get("voxel_size_um", (1.0, 1.0, 1.0)))  # (z,y,x) intended

        mask_paths = ctx.registry.latest(Keys.MASK_DIRS) or {}
        if not mask_paths:
            ctx.logger.info("[SegmentationMask] Keine MASK_DIRS in Registry gefunden.")
            return

        for struct_name, path in mask_paths.items():
            layer_name = f"{struct_name}_mask"

            try:
                mask_raw = tifffile.imread(path)
            except Exception as e:
                ctx.logger.warning(f"[SegmentationMask] Fehler beim Laden {struct_name} ({path}): {e}")
                continue

            ctx.logger.info(f"[SegmentationMask] {struct_name}: raw shape={getattr(mask_raw, 'shape', None)}, raw ndim={getattr(mask_raw, 'ndim', None)}")

            mask = _ensure_zyx(mask_raw, ctx, name=struct_name)
            if mask is None:
                continue

            # make sure integer labels
            mask = mask.astype(np.int32, copy=False)

            # scale must match mask.ndim (=3 here)
            scale = _match_scale_to_ndim(voxel, mask.ndim)

            ctx.logger.info(f"[SegmentationMask] {struct_name}: final shape={mask.shape}, ndim={mask.ndim}, scale={scale}")

            # robust upsert: recreate if ndim/shape differs
            if layer_name in viewer.layers:
                lyr = viewer.layers[layer_name]
                old_shape = getattr(getattr(lyr, "data", None), "shape", None)
                old_ndim = getattr(lyr, "ndim", None)

                if old_ndim != mask.ndim or tuple(old_shape) != tuple(mask.shape):
                    ctx.logger.warning(f"[SegmentationMask] {layer_name}: recreate (old_ndim={old_ndim}, old_shape={old_shape}) -> (ndim={mask.ndim}, shape={mask.shape})")
                    viewer.layers.remove(lyr)
                    viewer.add_labels(mask, name=layer_name, opacity=0.5, scale=scale)
                else:
                    lyr.data = mask
                    lyr.scale = scale
                    ctx.logger.info(f"[SegmentationMask] Update Layer {layer_name}.")
            else:
                viewer.add_labels(mask, name=layer_name, opacity=0.5, scale=scale)
                ctx.logger.info(f"[SegmentationMask] Füge Layer {layer_name} hinzu.")