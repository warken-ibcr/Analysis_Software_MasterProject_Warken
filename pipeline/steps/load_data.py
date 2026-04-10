# pipeline/steps/load_data.py
from dataclasses import dataclass
from core.context import RunContext
from core.registry import Keys
import tifffile
import numpy as np
import os
import re
from typing import Any, Dict, Optional, Tuple, Union
import subprocess, pathlib

_FLOAT_RE = r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?"

def _extract_first_float_after_key(text: str, key: str) -> Optional[float]:
    """
    Finds patterns like '... key = <float>' and returns the float.
    Robust to spaces and scientific notation.
    """
    pattern = rf"{re.escape(key)}\s*=\s*({_FLOAT_RE})"
    m = re.search(pattern, text)
    return float(m.group(1)) if m else None

def extract_scaling_xyz(
    metadata_or_info: Union[Dict[str, Any], str],
    *,
    allow_fallback_scaling_distance: bool = True
) -> Dict[str, float]:
    """
    Extract ScalingX, ScalingY, ScalingZ from ImageJ/OME-like metadata strings.
    
    Parameters
    ----------
    metadata_or_info : dict or str
        Either the full metadata dict (like tifffile returns) or the 'Info' string.
    allow_fallback_scaling_distance : bool
        If True, use fallback keys:
        'Scaling|Distance|Value #1/#2/#3' -> X/Y/Z
        
    Returns
    -------
    dict with keys: 'ScalingX', 'ScalingY', 'ScalingZ'
    
    Raises
    ------
    ValueError if any axis is missing.
    """
    if isinstance(metadata_or_info, dict):
        # Most tifffile ImageJ stacks store the long block in metadata['Info']
        info = metadata_or_info.get("Info", "")
        # As additional robustness, also concatenate the dict as string
        text = info + "\n" + str(metadata_or_info)
    else:
        text = metadata_or_info

    sx = _extract_first_float_after_key(text, "ScalingX")
    sy = _extract_first_float_after_key(text, "ScalingY")
    sz = _extract_first_float_after_key(text, "ScalingZ")

    # Fallback: some Zeiss/OME exports store it as Scaling|Distance|Value #i
    if allow_fallback_scaling_distance and (sx is None or sy is None or sz is None):
        fx = _extract_first_float_after_key(text, "Scaling|Distance|Value #1")
        fy = _extract_first_float_after_key(text, "Scaling|Distance|Value #2")
        fz = _extract_first_float_after_key(text, "Scaling|Distance|Value #3")
        sx = sx if sx is not None else fx
        sy = sy if sy is not None else fy
        sz = sz if sz is not None else fz

    missing = [k for k, v in {"ScalingX": sx, "ScalingY": sy, "ScalingZ": sz}.items() if v is None]
    if missing:
        # Sehr bewusst hart failen: Pixel size ist zu wichtig, um stillschweigend defaults zu nehmen.
        raise ValueError(f"Could not find {missing} in metadata/info text.")

    return {"ScalingX": sx, "ScalingY": sy, "ScalingZ": sz}

def extract_pixel_size_from_extent(
    metadata_or_info: Union[Dict[str, Any], str],
    *,
    default_unit: str = "microns"
) -> Dict[str, float]:
    """
    Extracts pixel sizes (dx, dy, dz) from Fiji-like lines:
      Width:  50.7434 microns (614)
      Height: 50.7434 microns (614)
      Depth:  50.5 microns (101)

    Returns pixel sizes in microns (dx, dy, dz) plus raw extents and pixel counts.

    Raises ValueError if any of Width/Height/Depth could not be found.
    """
    if isinstance(metadata_or_info, dict):
        text = (metadata_or_info.get("Info", "") or "") + "\n" + str(metadata_or_info)
    else:
        text = metadata_or_info

    def _parse_dim(label: str) -> Optional[Dict[str, Union[float, int, str]]]:
        # Accept "micron", "microns", "um", "µm" (and tolerate variable spacing)
        pattern = (
            rf"{label}\s*:\s*({_FLOAT_RE})\s*"
            rf"([A-Za-zµ]+)\s*\(\s*(\d+)\s*\)"
        )
        m = re.search(pattern, text)
        if not m:
            return None
        extent = float(m.group(1))
        unit = m.group(2)
        npx = int(m.group(3))
        return {"extent": extent, "unit": unit, "npx": npx}

    w = _parse_dim("Width")
    h = _parse_dim("Height")
    d = _parse_dim("Depth")

    missing = [name for name, val in [("Width", w), ("Height", h), ("Depth", d)] if val is None]
    if missing:
        raise ValueError(f"Could not find {missing} lines like 'Width: <value> microns (<n>)' in metadata/info text.")

    # Unit normalization (keep output in microns)
    def _to_microns(value: float, unit: str) -> float:
        u = unit.strip().lower()
        if u in ("micron", "microns", "um", "µm"):
            return value
        if u in ("nm", "nanometer", "nanometers"):
            return value / 1000.0
        if u in ("mm", "millimeter", "millimeters"):
            return value * 1000.0
        if u in ("m", "meter", "meters"):
            return value * 1e6
        # Unknown unit: assume default_unit
        du = default_unit.lower()
        if du in ("micron", "microns", "um", "µm"):
            return value
        raise ValueError(f"Unknown unit '{unit}' and default_unit '{default_unit}' not supported.")

    width_um  = _to_microns(w["extent"], w["unit"])
    height_um = _to_microns(h["extent"], h["unit"])
    depth_um  = _to_microns(d["extent"], d["unit"])

    nx, ny, nz = int(w["npx"]), int(h["npx"]), int(d["npx"])
    if nx <= 0 or ny <= 0 or nz <= 0:
        raise ValueError(f"Pixel counts must be positive. Got nx={nx}, ny={ny}, nz={nz}")

    dx = width_um / nx
    dy = height_um / ny
    dz = depth_um / nz

    return {
        "dx_um": dx, "dy_um": dy, "dz_um": dz,
        "width_um": width_um, "height_um": height_um, "depth_um": depth_um,
        "nx": nx, "ny": ny, "nz": nz,
    }

@dataclass
class LoadDataStep:
    """Lädt das Quellbild (.tif) und extrahiert Metadaten inkl. Auflösung."""

    name: str = "load_data"
    requires = {Keys.CONFIG}
    produces = {Keys.SOURCE_IMAGE, Keys.METADATA}

    def run(self, ctx: RunContext):
        cfg = ctx.config
        img_path = cfg.get("source_image", None)
        if img_path is None or not os.path.exists(img_path):
            raise FileNotFoundError(f"[LoadDataStep] Keine gültige Bildquelle gefunden: {img_path}")

        # --- 1) TIFF öffnen und Metadaten auslesen ---
        with tifffile.TiffFile(img_path) as tif:
            series = tif.series[0]
            page = tif.pages[0]
            #print("Data ImageWidth:", page.imagewidth)
            #print("Data:", page.tags["ImageDescription"].value)
            #print("Data XResolution:", page.tags["XResolution"].value)
            #print("Data YResolution:", page.tags["YResolution"].value)
            axes = getattr(series, "axes", None)
            shape = series.shape
            dtype = series.dtype
            metadata = {
                "axes": axes,
                "shape": shape,
                "dtype": str(dtype),
                "pages": len(tif.pages),
                "description": tif.pages[0].description if len(tif.pages) > 0 else None,
            }

            # physikalische Skalierung (Bio-Formats-kompatible Tags)
            voxel_size_um = None
            unit = "µm"

            try:
                # viele Mikroskope (z.B. Zeiss LSM) speichern Auflösung in
                # ImageDescription / ImageJ- oder OME-XML-Metadaten
                imagej_meta = tif.imagej_metadata or {}
                
                if "unit" in imagej_meta:
                    unit = imagej_meta["unit"]

                if "spacing" in imagej_meta:
                    dz = float(imagej_meta["spacing"])
                else:
                    dz = ctx.config.get("voxel_size", {}).get("z", 1.0)
                #print("TIF: ", tif.pages[0].tags)

                if "XResolution" in tif.pages[0].tags and "YResolution" in tif.pages[0].tags:
                    print("Found X/YResolution tags")
                    xres = tif.pages[0].tags["XResolution"].value
                    yres = tif.pages[0].tags["YResolution"].value
                    # XResolution-Tag gibt (Zähler, Nenner) an → Pixel per Einheit
                    dx = 1.0 / (xres[0] / xres[1])
                    dy = 1.0 / (yres[0] / yres[1])
                elif "ScalingX" in imagej_meta and "ScalingY" in imagej_meta:
                    print("Found ScalingX/ScalingY in ImageJ metadata")
                    scales = extract_scaling_xyz(imagej_meta)
                    dx = scales["ScalingX"]
                    dy = scales["ScalingY"] 
                    dz = scales["ScalingZ"]
                elif "scalingx" in imagej_meta and "scalingy" in imagej_meta:
                    print("Found scalingx/scalingy in ImageJ metadata")
                    scales = extract_scaling_xyz(imagej_meta)
                    dx = scales["scalingx"]
                    dy = scales["scalingy"] 
                    dz = scales["scalingz"]
                else:
                    print("Trying to extract pixel size from Extent lines")
                    dx = dy = ctx.config.get("voxel_size", {}).get("x", 1.0)
                z_correction =  0.7641  # 1 for testing 
                # For testing 
                #dx = dy = dz
                voxel_size_um = (
                    [z_correction * dz, dy, dx] if dz and dx and dy else None
                )
                #print("imagej_metadata:", tif.imagej_metadata)
                #print("page tags:", tif.pages[0].tags)
                print("voxel_size_um:", voxel_size_um)
                
            
            except Exception as e:
                ctx.logger.warning(f"[LoadDataStep] Konnte Auflösung nicht auslesen: {e}")

           
            metadata["voxel_size_um"] = voxel_size_um
            metadata["unisotropy"] = voxel_size_um[0] / voxel_size_um[1] if voxel_size_um and voxel_size_um[1] != 0 else None
            metadata["unit"] = unit

            # Bilddaten holen
            img = series.asarray()

        ctx.logger.info(f"[LoadDataStep] Eingelesen: {img_path}")
        ctx.logger.info(f"[LoadDataStep] Shape={shape}, dtype={dtype}, axes={axes}")
        ctx.logger.info(f"[LoadDataStep] Auflösung (µm): {voxel_size_um}")

        # --- 2) Formatprüfung ---
        if not axes:
            ctx.logger.warning("[LoadDataStep] Keine Achsen-Information im TIFF-Metadatenblock gefunden.")
        elif "Z" not in axes.upper():
            ctx.logger.warning("[LoadDataStep] Kein Z-Stapel erkannt – evtl. 2D-Aufnahme?")

        # --- 3) Datentyp angleichen ---
        if img.dtype not in (np.uint16, np.float32):
            ctx.logger.warning(f"[LoadDataStep] Nicht unterstützter Datentyp {img.dtype}, konvertiere zu float32")
            img = img.astype(np.float32)

        # --- 4) Speichern / Registry ---
        # 1️⃣  Originalquelle registrieren
        ctx.registry.put(Keys.SOURCE_IMAGE, img_path)
        ctx.registry.put(Keys.METADATA, metadata)

        # 2️⃣  Optional: Preview-Slice speichern, aber unter eigenem Key
        try:
            preview = series.asarray(key=0)
            preview_path = ctx.save_array(preview, "preview_slice.tif")
            ctx.registry.put(Keys.PREVIEW_IMAGE, preview_path)
            ctx.logger.info(f"[LoadDataStep] Preview Slice gespeichert unter {preview_path}")
        except Exception as e:
            ctx.logger.warning(f"[LoadDataStep] Kein Preview Slice erzeugt: {e}")

        