import numpy as np
from skimage.feature import blob_log
from skimage import filters, morphology


def run_blob_segmentation(img, struct_cfg):
    """
    3D-Blob-Detektion auf einem Bild/Stack.
    
    Erwartetes Input-Format:
    - 3D: (Z, Y, X)
    - 4D: (Z, C, Y, X)

    Rückgabe:
    - mask: uint8-Maske mit detektierten Blob-Regionen
    """

    channel_index = struct_cfg.get("channels", 0)

    # Blob-Parameter
    min_sigma = struct_cfg.get("min_sigma", 2.0)
    max_sigma = struct_cfg.get("max_sigma", 5.0)
    num_sigma = struct_cfg.get("num_sigma", 10)
    threshold = struct_cfg.get("threshold", 0.05)
    overlap = struct_cfg.get("overlap", 0.5)
    exclude_border = struct_cfg.get("exclude_border", False)

    # Vorverarbeitung
    do_background_subtraction = struct_cfg.get("background_subtraction", False)
    background_sigma = struct_cfg.get("background_sigma", 10.0)

    do_smoothing = struct_cfg.get("smoothing", True)
    smoothing_sigma = struct_cfg.get("smoothing_sigma", 1.0)

    min_blob_radius = struct_cfg.get("min_blob_radius", 1.5)
    max_blob_radius = struct_cfg.get("max_blob_radius", None)

    # ggf. Kanal extrahieren
    if img.ndim == 4:
        img_channel = np.squeeze(img[:, [channel_index], :, :], axis=1)
    else:
        img_channel = img

    img_channel = img_channel.astype(np.float32)

    # Falls komplett leer
    if np.max(img_channel) <= 0:
        return np.zeros_like(img_channel, dtype=np.uint8)

    # Intensitäten grob normalisieren
    img_proc = img_channel.copy()
    img_proc -= img_proc.min()
    if img_proc.max() > 0:
        img_proc /= img_proc.max()

    # optionale Hintergrundsubtraktion
    if do_background_subtraction:
        background = filters.gaussian(img_proc, sigma=background_sigma, preserve_range=True)
        img_proc = img_proc - background
        img_proc[img_proc < 0] = 0
        if img_proc.max() > 0:
            img_proc /= img_proc.max()

    # optionale Glättung
    if do_smoothing:
        img_proc = filters.gaussian(img_proc, sigma=smoothing_sigma, preserve_range=True)

    # 3D Blob Detection via LoG
    blobs = blob_log(
        img_proc,
        min_sigma=min_sigma,
        max_sigma=max_sigma,
        num_sigma=num_sigma,
        threshold=threshold,
        overlap=overlap,
        exclude_border=exclude_border,
    )

    # Leere Maske anlegen
    mask = np.zeros_like(img_proc, dtype=bool)

    # Keine Blobs gefunden
    if blobs is None or len(blobs) == 0:
        return mask.astype(np.uint8)

    # Blobmasken erzeugen
    zz, yy, xx = np.ogrid[
        0:img_proc.shape[0],
        0:img_proc.shape[1],
        0:img_proc.shape[2]
    ]

    for blob in blobs:
        # Für 3D isotrop typischerweise: z, y, x, sigma
        z, y, x = blob[:3]

        if len(blob) == 4:
            sigma = blob[3]
            sigma_z = sigma_y = sigma_x = sigma
        else:
            # falls skimage mehrere sigmas zurückgibt
            sigma_z, sigma_y, sigma_x = blob[3:6]

        # Näherung für Blob-Radius aus sigma
        # für 3D LoG ungefähr sqrt(3) * sigma
        rz = np.sqrt(3) * sigma_z
        ry = np.sqrt(3) * sigma_y
        rx = np.sqrt(3) * sigma_x

        # Größenfilter
        mean_radius = np.mean([rz, ry, rx])
        if mean_radius < min_blob_radius:
            continue
        if max_blob_radius is not None and mean_radius > max_blob_radius:
            continue

        # Ellipsoid um den Blob zeichnen
        ellipsoid = (
            ((zz - z) / max(rz, 1e-6)) ** 2 +
            ((yy - y) / max(ry, 1e-6)) ** 2 +
            ((xx - x) / max(rx, 1e-6)) ** 2
        ) <= 1

        mask |= ellipsoid

    # optionale Bereinigung sehr kleiner Komponenten
    min_size = struct_cfg.get("min_size", 5)
    mask = morphology.remove_small_objects(mask, min_size=min_size)

    return mask.astype(np.uint8)