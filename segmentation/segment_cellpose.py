import os
import numpy as np
import matplotlib
matplotlib.use("Agg")

from cellpose import models, core, io



def detect_axes_positions(axes: str):
    """
    Durchläuft den Achsenstring und sucht Positionen von Z und C.
    Gibt (pos_z, pos_c) zurück, oder None falls nicht gefunden.
    """
    pos_z, pos_c = None, None
    if not axes:
        return pos_z, pos_c

    axes = axes.strip().upper()
    for i, axis in enumerate(axes):
        if axis == "Z":
            pos_z = i
        elif axis == "C":
            pos_c = i
    return pos_z, pos_c

def run_cellpose_segmentation(img, ctx, struct_cfg, base_name):
    meta_data = ctx.registry.latest("metadata")
    meta_anisotropy = meta_data.get("unisotropy", None) if meta_data else None

    name            = struct_cfg["name"]
    channels        = struct_cfg.get("channels", [])
    model_type      = struct_cfg.get("model_type", "cyto3")
    do_3D           = struct_cfg.get("do_3D", False)
    diameter        = struct_cfg.get("diameter", 30)
    normalize       = struct_cfg.get("normalize", True)
    cellprob_th     = struct_cfg.get("cellprob_threshold", 0.0)
    flow3D_smooth   = struct_cfg.get("flow3D_smooth", 0)
    flow_th         = struct_cfg.get("flow_threshold", 0.5)
    niter           = struct_cfg.get("niter", 0)
    stitch_th       = struct_cfg.get("stitch_threshold", 0)
    min_size        = struct_cfg.get("min_size", 0)
    anisotropy      = meta_anisotropy if meta_anisotropy is not None else struct_cfg.get("anisotropy", 1.0)
    
    io.logger_setup() # run this to get printing of progress
    
    ctx.logger.info(
    f"[Cellpose] Struktur '{name}' -> Modell '{model_type}'\n"
    f"  anisotropy       = {anisotropy}\n"
    f"  channels         = {channels}\n"
    f"  diameter         = {diameter}\n"
    f"  normalize        = {normalize}\n"
    f"  cellprob_th      = {cellprob_th}\n"
    f"  flow3D_smooth    = {flow3D_smooth}\n"
    f"  flow_th          = {flow_th}\n"
    f"  niter            = {niter}\n"
    f"  stitch_th        = {stitch_th}\n"
    f"  min_size         = {min_size}"
    )

    if not core.use_gpu():
        raise RuntimeError("[Cellpose] Kein GPU-Zugriff – bitte CUDA überprüfen")

    meta = ctx.registry.latest("metadata")
    axes = meta.get("axes", None) 
    shape = meta.get("shape", img.shape)

    pos_z, pos_c = detect_axes_positions(axes)
    is_3d = pos_z is not None and shape[pos_z] > 1
    
    if not isinstance(channels, (list, tuple)):
        channels = [channels]
    
    ctx.logger.info(
    f"[Cellpose] Achsenanalyse -> axes={axes}, Z-Index={pos_z}, C-Index={pos_c}, 3D={is_3d}, Channels={channels}"
    )

    img_seg = img  # Fallback: falls keine Kanalachse erkannt
    if pos_c is not None and img.ndim > pos_c:
        n_channels = img.shape[pos_c]

        if not channels:
            ctx.logger.info(f"[Cellpose] Keine Kanäle spezifiziert – verwende alle ({n_channels})")
            img_seg = img
        else:
            valid_channels = [c for c in channels if 0 <= c < n_channels]
            if len(valid_channels) == 0:
                raise ValueError(
                    f"[Cellpose] Keine gültigen Kanäle in {channels} (n_channels={n_channels})"
                )

            # Wir müssen entlang der Channel-Achse auswählen
            slicer = [slice(None)] * img.ndim
            slicer[pos_c] = valid_channels
            img_seg = img[tuple(slicer)]
            ctx.logger.info(
                f"[Cellpose] Selektierte Kanäle: {valid_channels} (pos_c={pos_c}) -> new shape={img_seg.shape}"
            )
    else:
        ctx.logger.warning("[Cellpose] Keine Channel-Achse erkannt – verwende gesamtes Bild.")

    if diameter == 0:
        diameter = None  # Cellpose erwartet None für automatische Schätzung

    model = models.CellposeModel(gpu=True)

    masks, flows, _ = model.eval(
        img_seg,
        z_axis              = pos_z, 
        channel_axis        = pos_c,
        do_3D               = is_3d and do_3D,
        diameter            = diameter,
        normalize           = normalize,
        cellprob_threshold  = cellprob_th,
        flow3D_smooth       = flow3D_smooth,
        flow_threshold      = flow_th,
        niter               = niter,
        stitch_threshold    = stitch_th and is_3d,
        min_size            = min_size,
        anisotropy          = anisotropy,
        progress=True
    )


    result = {"mask": masks, "flows": flows}
    return result
