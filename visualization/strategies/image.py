# visualization/strategies/basic.py
import numpy as np
import tifffile
from core.registry import Keys
from visualization.vis_pipeline import VisualizationStrategy  # oder relativer Import anpassen

class ImageLayerStrategy(VisualizationStrategy):
    """Zeigt das Rohbild (source_image) an."""

    def visualize(self, viewer, ctx):
        # Nur reagieren, wenn der load_data-Step fertig war
        if getattr(ctx, "last_step_name", None) != "load_data":
            return
        
        src = ctx.registry.latest(Keys.SOURCE_IMAGE)
        if src is None:
            ctx.logger.warning("[ImageLayer] Keine SOURCE_IMAGE in Registry gefunden.")
            return

        meta = ctx.registry.latest(Keys.METADATA) or {}
        voxel = tuple(meta.get("voxel_size_um", (1.0, 1.0, 1.0)))

        img = tifffile.imread(src)

        # Beispiel: ZCYX oder CZYX etc. könntest du hier noch mit axes aus meta behandeln
        if img.ndim == 4:
            # Fall: (C, Z, Y, X) oder (Z, C, Y, X) -> hier nur simples Beispiel
            # Du kannst hier gerne noch deine Achsenlogik integrieren
            for ch in range(img.shape[1]):
                viewer.add_image(
                    img[:, ch, ...],
                    name=f"Channel_{ch}",
                    opacity=0.6,
                    colormap="gray",
                    scale=voxel,
                )
        elif img.ndim == 3:
            viewer.add_image(
                img,
                name="Image",
                opacity=0.6,
                colormap="gray",
                scale=voxel,
            )
        elif img.ndim == 2:
            viewer.add_image(
                img,
                name="Image",
                opacity=0.6,
                colormap="gray",
        
            )
        else:
            ctx.logger.warning(f"[ImageLayer] Unerwartete img.shape={img.shape}")
