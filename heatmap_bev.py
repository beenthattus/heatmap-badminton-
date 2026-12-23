"""Vẽ heatmap 2D nhìn từ trên xuống (bird's-eye view) từ danh sách vị trí (mét)."""
import cv2
import numpy as np

from court_detect import L, SEGMENTS, W

PX = 60          # pixel trên mỗi mét
MARGIN = 1.5     # lề quanh sân (mét), vì VĐV hay chạy ra ngoài vạch


def to_px(x, y):
    return int(round((x + MARGIN) * PX)), int(round((y + MARGIN) * PX))


def image_to_court(H, pts_px):
    """Đổi điểm chân trên ảnh (pixel) sang mét trên sân."""
    p = np.float32(pts_px).reshape(-1, 1, 2)
    return cv2.perspectiveTransform(p, np.linalg.inv(H)).reshape(-1, 2)


def draw_heatmap(points_m, sigma=0.30):
    w, h = int((W + 2 * MARGIN) * PX), int((L + 2 * MARGIN) * PX)
    img = np.full((h, w, 3), (62, 84, 40), np.uint8)
    cv2.rectangle(img, to_px(0, 0), to_px(W, L), (92, 122, 58), -1)

    acc = np.zeros((h, w), np.float32)
    for x, y in points_m:
        u, v = to_px(x, y)
        if 0 <= u < w and 0 <= v < h:
            acc[v, u] += 1
    acc = cv2.GaussianBlur(acc, (0, 0), sigma * PX)
    if acc.max() > 0:
        acc /= acc.max()
    color = cv2.applyColorMap(np.uint8(acc * 255), cv2.COLORMAP_JET)
    alpha = np.clip(acc / 0.25, 0, 1)[..., None] * 0.85      # chỗ ít đến thì trong suốt
    img = np.uint8(img * (1 - alpha) + color * alpha)

    for a, b in SEGMENTS:
        cv2.line(img, to_px(*a), to_px(*b), (255, 255, 255), 2, cv2.LINE_AA)
    cv2.line(img, to_px(-0.25, L / 2), to_px(W + 0.25, L / 2), (30, 30, 30), 5, cv2.LINE_AA)
    return img
