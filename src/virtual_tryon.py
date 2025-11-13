# src/virtual_tryon.py
import cv2
import numpy as np
from PIL import Image

def overlay_transparent(background_bgr, overlay_png_path, left_eye, right_eye, scale=2.2):
    bg = background_bgr.copy()
    eye_dist = np.linalg.norm(np.array(right_eye) - np.array(left_eye))
    glasses_img = Image.open(overlay_png_path).convert("RGBA")
    orig_w, orig_h = glasses_img.size
    new_w = int(scale * eye_dist)
    new_h = int(orig_h * (new_w / orig_w))
    glasses_img = glasses_img.resize((new_w, new_h), resample=Image.LANCZOS)

    mid_x = int((left_eye[0] + right_eye[0]) / 2)
    mid_y = int((left_eye[1] + right_eye[1]) / 2)
    x1 = mid_x - new_w // 2
    y1 = mid_y - new_h // 2

    glasses_np = np.array(glasses_img)
    h, w = bg.shape[:2]
    x2 = min(w, x1 + new_w)
    y2 = min(h, y1 + new_h)
    x1_clamped = max(0, x1)
    y1_clamped = max(0, y1)
    ox1 = x1_clamped - x1
    oy1 = y1_clamped - y1
    ox2 = ox1 + (x2 - x1_clamped)
    oy2 = oy1 + (y2 - y1_clamped)

    if x1_clamped >= x2 or y1_clamped >= y2:
        return bg

    alpha_overlay = glasses_np[oy1:oy2, ox1:ox2, 3] / 255.0
    overlay_rgb = glasses_np[oy1:oy2, ox1:ox2, :3]

    bg_region = bg[y1_clamped:y2, x1_clamped:x2]

    for c in range(3):
        bg_region[:, :, c] = (alpha_overlay * overlay_rgb[:, :, c] +
                              (1 - alpha_overlay) * bg_region[:, :, c])

    bg[y1_clamped:y2, x1_clamped:x2] = bg_region
    return bg
