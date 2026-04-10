# pipeline/steps/segment.py
from dataclasses import dataclass
from core.context import RunContext
from core.registry import Keys
from segmentation.segment_threshold import run_threshold_segmentation
from segmentation.segment_cellpose import run_cellpose_segmentation
from segmentation.segment_blob import run_blob_segmentation
import tifffile
import os
import numpy as np
from cellpose import io

@dataclass
class SegmentStep:
    name: str = "segment"
    safe_flow: bool = False
    requires = {Keys.SOURCE_IMAGE, Keys.METADATA}
    produces = {Keys.MASK_DIRS}

    def run(self, ctx: RunContext):
        cfg = ctx.config
        seg_structs = cfg.get("segmentation", [])
        img_path = ctx.registry.latest(Keys.SOURCE_IMAGE)
        if not seg_structs:
            ctx.logger.warning("[SegmentStep] Keine Segmentierungsstrukturen in params.yaml definiert.")
            return

        img = tifffile.imread(img_path)
        base_name = os.path.splitext(os.path.basename(img_path))[0]
        combined_results = {}

        for struct in seg_structs:
            name = struct["name"]
            method = struct.get("method", "cellpose")
            ctx.logger.info(f"[SegmentStep] Struktur: {name} | Methode: {method}")

            if method == "threshold":
                mask = run_threshold_segmentation(img, struct)
                
                save_dir = ctx.workdir / "masks"
                os.makedirs(save_dir, exist_ok=True)
                save_path = save_dir / f"{base_name}_{name}.tif"
                mask_paths = ctx.registry.latest(Keys.MASK_DIRS) or {}
                mask_paths[name] = str(save_dir / f"{base_name}_{name}_th_masks.tif")
                ctx.registry.put(Keys.MASK_DIRS, mask_paths)
                io.save_masks(img, mask, name ,save_path, png=False, tif=True, suffix='_th_masks')

                combined_results[f"{name}_mask"] = mask.astype(np.uint16)

            elif method == "cellpose":
                result = run_cellpose_segmentation(img, ctx, struct, base_name)
                
                
                # --- Speichern der Masken und Flows ---
                save_dir = ctx.workdir / "masks"
                os.makedirs(save_dir, exist_ok=True)
                save_path = save_dir / f"{base_name}_{name}.tif"
                mask_paths = ctx.registry.latest(Keys.MASK_DIRS) or {}
                mask_paths[name] = str(save_dir / f"{base_name}_{name}_cp_masks.tif")
                ctx.registry.put(Keys.MASK_DIRS, mask_paths)
                if self.safe_flow:
                    io.save_masks(img, result["mask"], result["flows"], save_path, png=False, tif=True, save_flows=True)
                    ctx.logger.info(f"[Save] Maske gespeichert: {save_path}")
                    flow_npz_path = ctx.workdir / "flows" / f"{base_name}_{name}_flows.npz"
                    ctx.registry.put(Keys.FLOW_DIRS, str(flow_npz_path))
                    os.makedirs(flow_npz_path.parent, exist_ok=True)
                    flow_dict = {f"flow_{i}": arr for i, arr in enumerate(result["flows"])}
                    np.savez(flow_npz_path, **flow_dict)
                    ctx.logger.info(f"[Save] Flows gespeichert: {flow_npz_path}")

                else:                    
                    io.save_masks(img, result["mask"], name, save_path, png=False, tif=True, suffix='_cp_masks')
                    ctx.logger.info(f"[Save] Maske gespeichert: {save_path}")
                    flow_npz_path = ctx.workdir / "flows" / f"{base_name}_{name}_flows.npz"
                    ctx.registry.put(Keys.FLOW_DIRS, str(flow_npz_path))
                    os.makedirs(flow_npz_path.parent, exist_ok=True)
                    flow_dict = {f"flow_{i}": arr for i, arr in enumerate(result["flows"])}
                    #np.savez(flow_npz_path, **flow_dict)
                    ctx.logger.info(f"[Save] Flows gespeichert: {flow_npz_path}")      
                               
                for key, value in result.items():
                    combined_results[f"{name}_{key}"] = value
    
            elif method == "blob_detection":
                mask = run_blob_segmentation(img, struct)
                save_dir = ctx.workdir / "masks"
                os.makedirs(save_dir, exist_ok=True)
                save_path = save_dir / f"{base_name}_{name}.tif"
                mask_paths = ctx.registry.latest(Keys.MASK_DIRS) or {}
                mask_paths[name] = str(save_dir / f"{base_name}_{name}_blob_masks.tif")
                ctx.registry.put(Keys.MASK_DIRS, mask_paths)
                io.save_masks(img, mask, name, save_path, png=False, tif=True, suffix='_blob_masks')
                combined_results[f"{name}_mask"] = mask.astype(np.uint16)

            else:
                ctx.logger.warning(f"[SegmentStep] Unbekannte Methode '{method}' für Struktur {name}")

        # Kombinierte Ergebnisse für NPZ speichern
        safe_results = {}

        for key, val in combined_results.items():
    
            if key.endswith("_mask") and isinstance(val, np.ndarray):
                safe_results[key] = val.astype(np.uint16)

            elif key.endswith("_flows") and isinstance(val, (list, tuple)):
                flow_dict = {f"{key}_flow{i}": arr for i, arr in enumerate(val)}
                safe_results.update(flow_dict)

        # Speichern
        out_path = ctx.workdir / f"{base_name}_all_structures.npz"
        #np.savez(out_path, **safe_results)

        #ctx.logger.info(f"[SAVE] Combined NPZ gespeichert: {out_path}")
        #ctx.registry.put(Keys.MASK_DATA, str(out_path))
        
