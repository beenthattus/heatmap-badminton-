"""Chay ca 3 model tren CUNG mot video, xuat 3 video rieng + 1 video so sanh.

Chay:   python so_sanh_3_model.py trantest.mp4

Tao ra trong ket_qua/:
    <ten>_random_forest.mp4   video + heatmap cua rieng Random Forest
    <ten>_cnn.mp4             video + heatmap cua rieng CNN
    <ten>_unet.mp4            video + heatmap cua rieng U-Net
    <ten>_so_sanh.mp4         video chung: 1 khung hinh voi 3 cham mau khac nhau,
                              3 heatmap canh nhau, va bang so lieu cap nhat theo thoi gian

Vi sao chay mot luot cho ca 3: de ca 3 model nhin DUNG cung mot khung hinh, cung mot
anh san trong, cung mot vung cat. Chay 3 lan rieng thi anh san trong co the khac nhau
(lay ngau nhien), nhu vay so sanh khong cong bang.
"""
import sys
import time
from pathlib import Path

import cv2
import numpy as np

GOC = Path(__file__).resolve().parent
sys.path[:0] = [str(GOC), str(GOC / "xu_ly_anh"), str(GOC / "random_forest"), str(GOC / "cnn")]
from buoc2_tim_goc import FPS, KHOP_SAN, SO_KHUNG, lay_khung, tim_goc_quay
from buoc3_tru_nen import SO_ANH, tao_nen
from buoc4_cat_san import cat_sang_goc, tien_xu_ly, tinh_khung_cat
from heatmap_bev import draw_heatmap, image_to_court
from tim_san import frame_score

RA = GOC / "ket_qua"
TIN_CAY = 0.5
CAO = 540                       # chieu cao hang tren cua video so sanh
CAO_BANG = 230                  # chieu cao bang so lieu
F = cv2.FONT_HERSHEY_SIMPLEX

# Mau BGR rieng cho tung model, dung thong nhat o cham, chu va vien
MODEL = [
    ("Random Forest", "random_forest", (60, 160, 255)),    # cam
    ("CNN",           "predict_cnn",   (60, 220, 255)),    # vang
    ("U-Net",         "predict_unet",  (80, 230, 80)),     # xanh la
]


def nap_cac_model():
    import importlib
    ra = []
    for ten, mod, mau in MODEL:
        print(f"   nap {ten}...", flush=True)
        ra.append((ten, importlib.import_module(mod).predict, mau))
    return ra


def thu(anh, cao):
    """Dua anh ve chieu cao `cao`, giu ti le. Be rong lam chan cho video."""
    rong = round(anh.shape[1] * cao / anh.shape[0] / 2) * 2
    return cv2.resize(anh, (rong, cao), interpolation=cv2.INTER_AREA)


def ve_bang(rong, giay, trang_thai, bo_canh_canh, tong_xet):
    """Bang so lieu cap nhat theo tung lan doan."""
    b = np.full((CAO_BANG, rong, 3), 28, np.uint8)
    cv2.putText(b, f"{giay:5.1f}s", (18, 34), F, 0.75, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(b, f"Khung xet: {tong_xet}   Bo vi can canh/replay: {bo_canh_canh}",
                (140, 34), F, 0.55, (170, 170, 170), 1, cv2.LINE_AA)
    cot = [18, 230, 430, 600, 760, 940, 1140]
    ten_cot = ["MODEL", "Vi tri (m)", "Tin cay", "Toc do", "Khung dung", "Da bo"]
    for x, t in zip(cot, ten_cot):
        cv2.putText(b, t, (x, 74), F, 0.52, (150, 150, 150), 1, cv2.LINE_AA)
    cv2.line(b, (14, 84), (rong - 14, 84), (70, 70, 70), 1)
    for i, (ten, mau, o) in enumerate(trang_thai):
        y = 118 + i * 36
        cv2.rectangle(b, (18, y - 14), (34, y + 2), mau, -1)
        cv2.putText(b, ten, (44, y), F, 0.58, (255, 255, 255), 1, cv2.LINE_AA)
        for x, t in zip(cot[1:], o):
            cv2.putText(b, t, (x, y), F, 0.58, mau, 1, cv2.LINE_AA)
    return b


def main(video):
    video = Path(video)
    RA.mkdir(exist_ok=True)
    print("1/4 Tim goc san...", flush=True)
    H, _ = tim_goc_quay(lay_khung(video, SO_KHUNG))
    if H is None:
        raise SystemExit("LOI: khong tim thay san trong video")

    print("2/4 Tao anh san trong...", flush=True)
    tot = [k for k in lay_khung(video, SO_ANH) if frame_score(k, H) >= KHOP_SAN]
    if not tot:
        raise SystemExit("LOI: khong co khung nao dung goc quay")
    nen = tao_nen(tot)

    print("3/4 Nap 3 model...", flush=True)
    models = nap_cac_model()

    cao_anh, rong_anh = nen.shape[:2]
    kc = tinh_khung_cat(H, rong_anh, cao_anh)
    cap = cv2.VideoCapture(str(video))
    fps = cap.get(cv2.CAP_PROP_FPS)
    buoc = max(1, round(fps / FPS))
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")

    # moi model giu rieng: danh sach diem, heatmap dang ve, vi tri truoc do, bo dem
    diem = [[] for _ in models]
    hm = [thu(draw_heatmap([]), CAO) for _ in models]
    truoc = [None] * len(models)        # (x_met, y_met, giay)
    toc_do = ["-"] * len(models)
    bo = [0] * len(models)
    rieng = [None] * len(models)        # VideoWriter cho tung model
    chung = None
    xet = canh_canh = 0
    t0 = time.perf_counter()
    i = 0

    print("4/4 Chay 3 model tren tung khung...", flush=True)
    while cap.grab():
        if i % buoc:
            i += 1
            continue
        ok, khung = cap.retrieve()
        i += 1
        if not ok:
            continue
        xet += 1
        giay = (i - 1) / fps
        dung_goc = frame_score(khung, H) >= KHOP_SAN
        anh_chung = khung.copy()                      # ve ca 3 cham
        anh_rieng = [khung.copy() for _ in models]    # moi anh chi ve cham cua chinh no
        trang_thai = []

        if not dung_goc:
            canh_canh += 1
            for a in [anh_chung] + anh_rieng:
                cv2.putText(a, "BO: can canh / replay", (16, 34), F, 0.8,
                            (60, 60, 255), 2, cv2.LINE_AA)
            for k, (ten, _, mau) in enumerate(models):
                trang_thai.append((ten, mau, ["-", "-", "-", str(len(diem[k])), str(bo[k])]))
        else:
            anh = tien_xu_ly(khung, nen, kc)          # ca 3 model dung CHUNG anh nay
            for k, (ten, predict, mau) in enumerate(models):
                x, y, tin = predict(anh)
                gx, gy = cat_sang_goc(x, y, kc)
                if tin >= TIN_CAY:
                    diem[k].append((gx, gy))
                    met = image_to_court(H, [(gx, gy)])[0]
                    if truoc[k] is not None and giay - truoc[k][2] < 0.35:
                        d = np.hypot(met[0] - truoc[k][0], met[1] - truoc[k][1])
                        toc_do[k] = f"{d / (giay - truoc[k][2]):.1f} m/s"
                    else:
                        toc_do[k] = "-"
                    truoc[k] = (met[0], met[1], giay)
                    vi_tri = f"{met[0]:.2f}, {met[1]:.2f}"
                    for a in (anh_chung, anh_rieng[k]):
                        cv2.circle(a, (round(gx), round(gy)), 11, mau, 3, cv2.LINE_AA)
                    if len(diem[k]) % 5 == 1:
                        hm[k] = thu(draw_heatmap(image_to_court(H, diem[k])), CAO)
                else:
                    bo[k] += 1
                    vi_tri, toc_do[k] = "- bo -", "-"
                trang_thai.append((ten, mau, [vi_tri, f"{tin:.2f}", toc_do[k],
                                              str(len(diem[k])), str(bo[k])]))

        # --- 3 video rieng: khung hinh (chi cham cua no) + heatmap cua no ---
        for k in range(len(models)):
            hinh = np.hstack([thu(anh_rieng[k], CAO), hm[k]])
            if rieng[k] is None:
                rieng[k] = cv2.VideoWriter(str(RA / f"{video.stem}_{MODEL[k][1]}.mp4"),
                                           fourcc, FPS, hinh.shape[1::-1])
            rieng[k].write(hinh)

        # --- video so sanh: 1 khung hinh voi 3 cham + 3 heatmap + bang ---
        anh_v = thu(anh_chung, CAO)
        tren = np.hstack([anh_v] + hm)
        for k, (ten, _, mau) in enumerate(models):
            x0 = anh_v.shape[1] + sum(h.shape[1] for h in hm[:k])
            cv2.rectangle(tren, (x0, 0), (x0 + hm[k].shape[1] - 1, CAO - 1), mau, 3)
            cv2.putText(tren, ten, (x0 + 10, 30), F, 0.62, mau, 2, cv2.LINE_AA)
        hinh = np.vstack([tren, ve_bang(tren.shape[1], giay, trang_thai, canh_canh, xet)])
        if chung is None:
            chung = cv2.VideoWriter(str(RA / f"{video.stem}_so_sanh.mp4"), fourcc, FPS,
                                    hinh.shape[1::-1])
        chung.write(hinh)
        if xet % 50 == 0:
            print(f"   {xet} khung, {time.perf_counter()-t0:.0f}s", flush=True)

    cap.release()
    for r in rieng:
        if r:
            r.release()
    if chung:
        chung.release()

    print(f"\nTong khung xet           : {xet}")
    print(f"Bo vi can canh / replay  : {canh_canh}")
    for k, (ten, _, _) in enumerate(models):
        print(f"{ten:<24} : dung {len(diem[k])}, bo vi khong chac {bo[k]}")
    print(f"\nThoi gian chay: {time.perf_counter()-t0:.0f}s")
    print("Ket qua trong", RA)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "trantest.mp4")
