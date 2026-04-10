import numpy as np
import tifffile
from skimage import measure
from core.registry import Keys
from visualization.vis_pipeline import VisualizationStrategy  # oder relativer Import anpassen


class CombinedClusterMaskStrategy(VisualizationStrategy):
    """
    Zeigt Segmentierungs-Masken pro Struktur an.
    Erwartet: Keys.MASK_PATHS in der Registry (dict name->pfad).
    """

    def visualize(self, viewer, ctx):
        if getattr(ctx, "last_step_name", None) != "contact_analysis":
            return
        
        meta = ctx.registry.latest(Keys.METADATA) or {}
        voxel = tuple(meta.get("voxel_size_um", (1.0, 1.0, 1.0)))

        mask_path = ctx.registry.latest(Keys.REFINED_CLUSTER_MASK_PATH) or {}
        if not mask_path:
            ctx.logger.info("[CombinedClusterMask] Keine MASK_PATHS in Registry gefunden.")
            return

        struct_name = "combined_cluster_mask"
        
        try:
            mask = tifffile.imread(mask_path)
        except Exception as e:
            ctx.logger.warning(f"[CombinedClusterMask] Fehler beim Laden {struct_name} ({mask_path}): {e}")
            return  # wichtig, sonst läuft Code mit undefiniertem mask weiter

        # ------------------------------
        # ROBUSTNESS PATCH START
        # ------------------------------

        # 1) Dimensionalität stabilisieren (immer 3D: Z,Y,X)
        if mask.ndim == 2:
            mask = mask[None, ...]
        elif mask.ndim > 3:
            mask = np.squeeze(mask)
            if mask.ndim == 2:
                mask = mask[None, ...]
            if mask.ndim != 3:
                ctx.logger.error(f"[CombinedClusterMask] Unerwartete mask.ndim={mask.ndim}, shape={mask.shape}")
                return

        # 2) Labels als int32
        mask = mask.astype(np.int32, copy=False)

        # 3) scale/voxel an Dimensionalität anpassen
        voxel = tuple(voxel)
        if len(voxel) != mask.ndim:
            if len(voxel) > mask.ndim:
                voxel = voxel[-mask.ndim:]
            else:
                voxel = (1.0,) * (mask.ndim - len(voxel)) + voxel

        ctx.logger.info(
            f"[CombinedClusterMask] {struct_name}: shape={mask.shape}, ndim={mask.ndim}, scale={voxel}"
        )

        layer_name = f"{struct_name}"

        # 4) Layer robust updaten oder neu erzeugen
        if layer_name in viewer.layers:
            lyr = viewer.layers[layer_name]
            old_ndim = getattr(lyr.data, "ndim", None)

            if old_ndim != mask.ndim:
                ctx.logger.warning(
                    f"[CombinedClusterMask] ndim-Wechsel {old_ndim} -> {mask.ndim}, recreating layer."
                )
                viewer.layers.remove(lyr)
                viewer.add_labels(mask, name=layer_name, opacity=0.5, scale=voxel)
            else:
                if tuple(lyr.data.shape) != tuple(mask.shape):
                    ctx.logger.warning(
                        f"[CombinedClusterMask] shape-Wechsel {lyr.data.shape} -> {mask.shape}, recreating layer."
                    )
                    viewer.layers.remove(lyr)
                    viewer.add_labels(mask, name=layer_name, opacity=0.5, scale=voxel)
                else:
                    lyr.data = mask
                    lyr.scale = voxel
                    ctx.logger.info(f"[CombinedClusterMask] Update Layer {layer_name}.")
        else:
            viewer.add_labels(mask, name=layer_name, opacity=0.5, scale=voxel)
            ctx.logger.info(f"[CombinedClusterMask] Füge Layer {layer_name} hinzu.")

        # ------------------------------
        # ROBUSTNESS PATCH END
        # ------------------------------
