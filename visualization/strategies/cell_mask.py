import numpy as np
import tifffile
from skimage import measure
from core.registry import Keys
from visualization.vis_pipeline import VisualizationStrategy  # oder relativer Import anpassen


class RelabeledCellMaskStrategy(VisualizationStrategy):
    """
    Zeigt Segmentierungs-Masken pro Struktur an.
    Erwartet: Keys.MASK_PATHS in der Registry (dict name->pfad).
    """

    def visualize(self, viewer, ctx):
        if getattr(ctx, "last_step_name", None) != "build_cells":
            return
        
        meta = ctx.registry.latest(Keys.METADATA) or {}
        voxel = tuple(meta.get("voxel_size_um", (1.0, 1.0, 1.0)))

        mask_path = ctx.registry.latest(Keys.RELABELED_MASK_DIRS) or {}
        if not mask_path:
            ctx.logger.info("[RelabeledCellMask] Keine MASK_PATHS in Registry gefunden.")
            return

        struct_name = "relabeled_cytoplasm"
        
        try:
            mask = tifffile.imread(mask_path)
        except Exception as e:
            ctx.logger.warning(f"[RelabeledCellMask] Fehler beim Laden {struct_name} ({mask_path}): {e}")

        ctx.logger.info(
            f"[RelabeledCellMask] {struct_name}: shape={mask.shape}, voxel_size(meta)={voxel}"
            )
        ...
            
        layer_name = f"{struct_name}"

        if layer_name in viewer.layers:
            viewer.layers[layer_name].data = mask
            viewer.layers[layer_name].scale = voxel
            ctx.logger.info(f"[RelabeledCellMask] Update Layer {layer_name}.")
        else:
            viewer.add_labels(
                mask,
                name=layer_name,
                opacity=0.5,
                scale=voxel,
            )
            ctx.logger.info(f"[RelabeledCellMask] Füge Layer {layer_name} hinzu.")
