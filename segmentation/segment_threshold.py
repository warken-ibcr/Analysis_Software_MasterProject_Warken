import numpy as np
from skimage import morphology

def run_threshold_segmentation(img, struct_cfg):
    relative_low  = struct_cfg.get("relative_low", 0.2)
    relative_high = struct_cfg.get("relative_high", 0.9)
    min_size      = struct_cfg.get("min_size", 10)
    channel_index = struct_cfg.get("channels", 0)

    # ggf. Kanal extrahieren
    if img.ndim == 4:
        img_channel = np.squeeze(img[:, [channel_index], :, :], axis=1)
    else:
        img_channel = img

    mask = np.zeros_like(img_channel, dtype=bool)
    for z in range(img_channel.shape[0]):
        slice_img = img_channel[z]
        max_val = slice_img.max()
        low = max_val * relative_low
        high = max_val * relative_high
        slice_mask = (slice_img > low) & (slice_img < high)
        slice_mask = morphology.remove_small_objects(slice_mask, min_size=min_size)
        mask[z] = slice_mask

    return mask.astype(np.uint8)
