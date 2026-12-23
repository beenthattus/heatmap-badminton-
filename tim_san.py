"""Tự nhận diện sân cầu lông (góc quay truyền hình, từ phía sau) - không cần click.

Hệ tọa độ sân (mét), nhìn từ trên xuống:
    x: 0 (trái) -> 6.10 (phải)
    y: 0 (vạch cuối sân XA) -> 13.40 (vạch cuối sân GẦN camera), lưới ở y = 6.70
"""
import os
import sys
from itertools import combinations

import cv2
import numpy as np

W, L = 6.10, 13.40
X_LINES = [0.0, 0.46, 5.64, 6.10]                  # biên đôi, biên đơn
Y_LINES = [0.0, 0.76, 4.72, 8.68, 12.64, 13.40]    # cuối sân, giao cầu dài, giao cầu ngắn
SEGMENTS = (
    [((x, 0.0), (x, L)) for x in X_LINES]
    + [((0.0, y), (W, y)) for y in Y_LINES]
    + [((W / 2, 0.0), (W / 2, 4.72)), ((W / 2, 8.68), (W / 2, L))]
)
CORNERS = np.float32([[0, 0], [W, 0], [W, L], [0, L]])   # xa-trái, xa-phải, gần-phải, gần-trái

# ----- NỬA SÂN GẦN CAMERA: từ lưới (y = 6.70) đến vạch cuối sân gần (y = 13.40) -----
NET_Y = L / 2
HALF_CORNERS = np.float32([[0, NET_Y], [W, NET_Y], [W, L], [0, L]])  # lưới-trái, lưới-phải, gần-phải, gần-trái
HALF_SEGMENTS = (
    [((x, NET_Y), (x, L)) for x in X_LINES]
    + [((0.0, y), (W, y)) for y in [NET_Y] + [y for y in Y_LINES if y > NET_Y]]
    + [((W / 2, 8.68), (W / 2, L))]
)

WORK_W = 1280                                            # chuẩn hóa bề rộng ảnh khi xử lý
MIN_SCORE = 0.85                                         # dưới ngưỡng này: coi như không chắc


def _sample(n):
    t = np.linspace(0.02, 0.98, n)[:, None]
    return np.concatenate([np.float64(a) + t * (np.float64(b) - np.float64(a)) for a, b in SEGMENTS])


def project(H, pts):
    p = np.c_[np.asarray(pts, float), np.ones(len(pts))] @ H.T
    return p[:, :2] / p[:, 2:]


def line_response(img):
    """Làm nổi các nét TRẮNG và MẢNH (vạch sân), bỏ qua mảng trắng lớn và chữ màu."""
    m = img.min(axis=2)                                   # chỉ màu trắng mới sáng ở cả 3 kênh
    k = cv2.getStructuringElement(cv2.MORPH_RECT, (15, 15))
    return cv2.morphologyEx(m, cv2.MORPH_TOPHAT, k)


def _find_lines(mask, keep=12):
    """Hough -> gộp các đoạn thẳng hàng -> (nhóm ngang, nhóm dọc), mỗi đường là (a, b, c)."""
    segs = cv2.HoughLinesP(mask, 1, np.pi / 360, 60, minLineLength=70, maxLineGap=25)
    if segs is None:
        return [], []
    segs = segs.reshape(-1, 4).astype(float)
    length = np.hypot(segs[:, 2] - segs[:, 0], segs[:, 3] - segs[:, 1])
    groups = []                                           # [đường, tổng độ dài]
    for i in np.argsort(-length):
        x1, y1, x2, y2 = segs[i]
        for g in groups:
            a, b, c = g[0]
            if abs(a * x1 + b * y1 + c) < 4 and abs(a * x2 + b * y2 + c) < 4:
                g[1] += length[i]
                break
        else:
            n = np.array([y1 - y2, x2 - x1]) / length[i]
            groups.append([(n[0], n[1], -n @ [x1, y1]), length[i]])
    hor, ver = [], []
    for ln, s in sorted(groups, key=lambda g: -g[1]):
        ang = np.degrees(np.arctan2(abs(ln[0]), abs(ln[1])))   # 0 độ = nằm ngang
        if ang < 12 and len(hor) < keep:
            hor.append(ln)
        elif ang > 20 and len(ver) < keep:
            ver.append(ln)
    return hor, ver


def court_score(H, near_mask, pts=_sample(16)):
    """Tỉ lệ vạch sân lý thuyết trùng với vạch trắng thật trong ảnh (0..1)."""
    p = np.round(project(H, pts)).astype(int)
    h, w = near_mask.shape
    ok = (p[:, 0] >= 0) & (p[:, 0] < w) & (p[:, 1] >= 0) & (p[:, 1] < h)
    hit = np.zeros(len(p))
    hit[ok] = near_mask[p[ok, 1], p[ok, 0]] > 0
    return hit.mean()


def _refine(H, resp, iters=4):
    """Kéo từng điểm trên vạch lý thuyết về đúng tâm vạch trắng rồi tính lại homography."""
    n = 40
    t = np.linspace(0.02, 0.98, n)[:, None]
    blur = cv2.GaussianBlur(resp.astype(np.float32), (0, 0), 1.0)
    for r in [7, 5, 4, 3][:iters]:
        src, dst = [], []
        off = np.arange(-r, r + 0.1, 0.5)
        for a, b in SEGMENTS:
            c = np.float64(a) + t * (np.float64(b) - np.float64(a))
            p = project(H, c)
            d = p[-1] - p[0]
            nrm = np.array([-d[1], d[0]]) / (np.hypot(*d) + 1e-9)
            q = p[:, None] + off[None, :, None] * nrm
            v = cv2.remap(blur, q[..., 0].astype(np.float32), q[..., 1].astype(np.float32), cv2.INTER_LINEAR)
            good = v.max(1) > 12
            wgt = np.where(v > 0.5 * v.max(1, keepdims=True), v, 0)
            best = (wgt * off).sum(1) / np.maximum(wgt.sum(1), 1e-6)
            src.append(c[good])
            dst.append((p + best[:, None] * nrm)[good])
        src, dst = np.concatenate(src), np.concatenate(dst)
        if len(src) < 40:
            return H
        H2, _ = cv2.findHomography(src, dst, cv2.RANSAC, 2.0)
        if H2 is None:
            return H
        H = H2
    return H


def detect_court(img):
    """Trả về (H, điểm số). H đổi mét trên sân -> pixel trên ảnh gốc. Không thấy sân: (None, điểm)."""
    s = WORK_W / img.shape[1]
    im = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR)
    h, w = im.shape[:2]
    resp = line_response(im)
    mask = np.uint8(resp > 22) * 255
    near = cv2.dilate(mask, np.ones((5, 5), np.uint8))
    hor, ver = _find_lines(mask)
    if len(hor) < 2 or len(ver) < 2:
        return None, 0.0

    # Mỗi tứ giác (2 đường ngang x 2 đường dọc) -> homography từ hình vuông đơn vị
    quads = []
    cross = lambda p, q: (lambda v: v[:2] / v[2] if abs(v[2]) > 1e-9 else np.full(2, 1e9))(np.cross(p, q))
    for h1, h2 in combinations(hor, 2):
        for v1, v2 in combinations(ver, 2):
            a, b = cross(h1, v1), cross(h1, v2)
            c, d = cross(h2, v1), cross(h2, v2)
            if a[1] > c[1]:
                a, b, c, d = c, d, a, b
            if a[0] > b[0]:
                a, b, c, d = b, a, d, c
            if c[0] < d[0] and min(c[1] - a[1], d[1] - b[1]) > 15 and b[0] - a[0] > 30:
                quads.append([a, b, d, c])
    if not quads:
        return None, 0.0
    unit = np.float32([[0, 0], [1, 0], [1, 1], [0, 1]])
    H0 = np.stack([cv2.getPerspectiveTransform(unit, np.float32(q)) for q in quads])

    # Giả sử tứ giác đó ứng với cặp vạch nào trên sân thật -> thử hết
    A = []
    for x0, x1 in combinations(X_LINES, 2):
        for y0, y1 in combinations(Y_LINES, 2):
            A.append([[1 / (x1 - x0), 0, -x0 / (x1 - x0)], [0, 1 / (y1 - y0), -y0 / (y1 - y0)], [0, 0, 1]])
    Hs = np.einsum("aij,bjk->abik", H0, np.array(A)).reshape(-1, 3, 3)

    # Loại nhanh các giả thuyết vô lý theo vị trí 4 góc
    c4 = np.einsum("nij,kj->nki", Hs, np.c_[CORNERS, np.ones(4)])
    sane = (np.abs(c4[..., 2]) > 1e-9).all(1) & ((c4[..., 2] > 0).all(1) | (c4[..., 2] < 0).all(1))
    Hs, c4 = Hs[sane], c4[sane]
    c4 = c4[..., :2] / c4[..., 2:]
    top, bot = c4[:, 1, 0] - c4[:, 0, 0], c4[:, 2, 0] - c4[:, 3, 0]
    tall = c4[:, 2:, 1].mean(1) - c4[:, :2, 1].mean(1)
    ok = ((top > 0.10 * w) & (bot > 0.30 * w) & (bot < 1.15 * w) & (top < 0.95 * bot) & (tall > 0.20 * h)
          & (c4[..., 0] > -0.1 * w).all(1) & (c4[..., 0] < 1.1 * w).all(1)
          & (c4[..., 1] > 0).all(1) & (c4[..., 1] < 1.08 * h).all(1))
    Hs = Hs[ok]
    if not len(Hs):
        return None, 0.0

    # Chấm điểm: vạch lý thuyết có nằm trên vạch trắng không
    pts = np.c_[_sample(8), np.ones(8 * len(SEGMENTS))]
    scores = []
    for i in range(0, len(Hs), 20000):
        p = np.einsum("nij,kj->nki", Hs[i:i + 20000], pts)
        p = np.round(p[..., :2] / p[..., 2:]).astype(int)
        inside = (p[..., 0] >= 0) & (p[..., 0] < w) & (p[..., 1] >= 0) & (p[..., 1] < h)
        p[~inside] = 0
        scores.append(((near[p[..., 1], p[..., 0]] > 0) & inside).mean(1))
    scores = np.concatenate(scores)

    tight = cv2.dilate(mask, np.ones((3, 3), np.uint8))
    best, best_s = None, -1.0
    for i in np.argsort(-scores)[:15]:
        H = _refine(Hs[i], resp)
        sc = court_score(H, tight)
        if sc > best_s:
            best, best_s = H, sc
    if best_s < MIN_SCORE:
        return None, best_s
    H = np.diag([1 / s, 1 / s, 1.0]) @ best
    return H / H[2, 2], best_s


def frame_score(img, H):
    """Khung hình này có đúng góc quay đã nhận diện không? Dùng để bỏ replay / cận cảnh."""
    s = WORK_W / img.shape[1]
    im = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR)
    near = cv2.dilate(np.uint8(line_response(im) > 22) * 255, np.ones((5, 5), np.uint8))
    return court_score(np.diag([s, s, 1.0]) @ H, near)


def detect_from_frames(frames):
    """Nhiều khung rải đều trong video -> chọn góc quay xuất hiện NHIỀU NHẤT, không phải khung đầu tiên."""
    found = [(H, s) for H, s in map(detect_court, frames) if H is not None]
    if not found:
        return None, 0
    quads = [project(H, CORNERS) for H, _ in found]
    tol = 0.015 * frames[0].shape[1]
    votes = [sum(np.abs(q - r).max() < tol for r in quads) for q in quads]
    i = max(range(len(found)), key=lambda k: (votes[k], found[k][1]))
    return found[i][0], votes[i]


def in_near_half(H, points, margin=1.0):
    """Điểm pixel nào nằm trong nửa sân gần? margin: cho phép ra ngoài biên bao nhiêu mét.

    Không nới qua phía lưới, để không lấy nhầm người chơi bên kia.
    """
    p = project(np.linalg.inv(H), points)
    return ((p[:, 0] >= -margin) & (p[:, 0] <= W + margin)
            & (p[:, 1] >= NET_Y) & (p[:, 1] <= L + margin))


# =====================================================================
# PHẦN CHẠY CHƯƠNG TRÌNH (phần trên chỉ định nghĩa hàm, chưa gọi hàm nào)
# =====================================================================
DUONG_DAN = "anh_san.jpg"      # <-- SỬA thành tên ảnh hoặc video của bạn
SO_KHUNG = 15                  # số khung hình lấy ra nếu là video


def doc_anh(duong_dan):
    """Như cv2.imread nhưng đọc được cả đường dẫn có dấu tiếng Việt trên Windows."""
    return cv2.imdecode(np.fromfile(duong_dan, np.uint8), cv2.IMREAD_COLOR)


def doc_khung_hinh(duong_dan):
    """Trả về danh sách khung hình: 1 khung nếu là ảnh, nhiều khung rải đều nếu là video."""
    if not duong_dan.lower().endswith((".mp4", ".avi", ".mov", ".mkv", ".webm")):
        anh = doc_anh(duong_dan)
        return [] if anh is None else [anh]
    cap = cv2.VideoCapture(duong_dan)
    tong = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    khung = []
    for vt in np.linspace(0.05, 0.95, SO_KHUNG) * tong:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(vt))
        ok, f = cap.read()
        if ok:
            khung.append(f)
    cap.release()
    return khung


def ve_san(img, H):
    """Vẽ NỬA SÂN GẦN: tô nhẹ vùng sân và vạch đỏ."""
    vung = img.copy()
    cv2.fillPoly(vung, [np.round(project(H, HALF_CORNERS)).astype(np.int32)], (0, 255, 255))
    out = cv2.addWeighted(vung, 0.2, img, 0.8, 0)
    day = max(2, img.shape[1] // 640)
    for a, b in HALF_SEGMENTS:
        p, q = np.round(project(H, [a, b])).astype(int).tolist()
        cv2.line(out, p, q, (0, 0, 255), day)
    return out


def main():
    duong_dan = sys.argv[1] if len(sys.argv) > 1 else DUONG_DAN
    if not os.path.isfile(duong_dan):                      # thử tìm cạnh file code này
        canh_code = os.path.join(os.path.dirname(os.path.abspath(__file__)), duong_dan)
        if os.path.isfile(canh_code):
            duong_dan = canh_code
    print("Dang mo:", os.path.abspath(duong_dan))
    if not os.path.isfile(duong_dan):
        print("LOI: khong co file nay. Kiem tra lai ten file va thu muc.")
        return
    khung = doc_khung_hinh(duong_dan)
    if not khung:
        print("LOI: co file nhung OpenCV khong doc duoc.")
        return

    print(f"Doc duoc {len(khung)} khung hinh, dang tim san...")
    H, so_phieu = detect_from_frames(khung)
    if H is None:
        diem = max(detect_court(f)[1] for f in khung)
        print(f"KHONG TIM THAY SAN: diem cao nhat {diem:.2f}, can it nhat {MIN_SCORE}")
        cv2.imwrite("vach_trang.png", np.uint8(line_response(khung[0]) > 22) * 255)
        print("Mo vach_trang.png xem vach san co hien ro khong.")
        return

    anh = max(khung, key=lambda f: frame_score(f, H))      # khung khớp với sân nhất
    print(f"THAY NUA SAN GAN: {so_phieu}/{len(khung)} khung cung goc quay, "
          f"do khop {frame_score(anh, H):.2f}")
    ten_goc = ["luoi-trai", "luoi-phai", "gan-phai", "gan-trai"]
    for ten, (x, y) in zip(ten_goc, project(H, HALF_CORNERS)):
        print(f"  {ten:9s} x = {x:7.1f}   y = {y:7.1f}")
    ket_qua = ve_san(anh, H)
    cv2.imwrite("ket_qua.png", ket_qua)
    print("Da luu anh:", os.path.abspath("ket_qua.png"))
    try:                                                   # hiện cửa sổ nếu máy hỗ trợ
        cv2.imshow("San cau long - nhan phim bat ky de dong", ket_qua)
        cv2.waitKey(0)
        cv2.destroyAllWindows()
    except cv2.error:
        pass


if __name__ == "__main__":
    main()
