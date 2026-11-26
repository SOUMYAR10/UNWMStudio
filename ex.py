import numpy as np
from PIL import Image

# Load the clean white-background page
img_white = np.array(Image.open("E:\\Projects\\Scripts\\cli\\숭늉버블티\\2화\\page_001.webp").convert("RGB"), dtype=np.float32)

# 1. Auto-locate the watermark region on page_001.webp (lower half, non-white pixels)
h, w, _ = img_white.shape
roi_y_start = int(h * 0.65)
roi_y_end = int(h * 0.90)
roi = img_white[roi_y_start:roi_y_end, :, :]

# Find bounding box of all non-white pixels (threshold < 252 to ignore slight webp compression noise)
mask = np.any(roi < 252, axis=2)
ys, xs = np.where(mask)

if len(ys) == 0:
    raise SystemExit("No watermark found in ROI.")

pad = 4
y1 = max(0, ys.min() - pad) + roi_y_start
y2 = min(h, ys.max() + pad + 1) + roi_y_start
x1 = max(0, xs.min() - pad)
x2 = min(w, xs.max() + pad + 1)

crop = img_white[y1:y2, x1:x2]

# 2. Convert grayscale-on-white to RGBA
# For a neutral gray watermark on pure white (255), assuming black/dark-gray ink (W = 0):
# C = (1 - alpha) * 255  =>  alpha = 1 - (C / 255)
# If the watermark fill is light gray (e.g., OKTOON interior) with a darker outline,
# using luminance-based alpha preserves both the soft fill and crisp outline on any background.
gray = np.mean(crop, axis=2)

# Clean near-white compression artifacts to full transparency
gray = np.where(gray > 250, 255.0, gray)

alpha = np.clip(255.0 - gray, 0, 255)

# Build RGBA image (black RGB with derived alpha; adjust RGB if you want a gray tint)
rgba = np.zeros((crop.shape[0], crop.shape[1], 4), dtype=np.uint8)
rgba[:, :, 0] = 0
rgba[:, :, 1] = 0
rgba[:, :, 2] = 0
rgba[:, :, 3] = alpha.astype(np.uint8)

out = Image.fromarray(rgba, mode="RGBA")
out.save("oktoon_wm.png")
print(f"Saved oktoon_wm.png ({out.width}x{out.height}) from bbox ({x1}, {y1}, {x2}, {y2})")