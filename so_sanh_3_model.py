"""Chay ca 3 model tren CUNG mot video, xuat 3 video rieng + 1 video so sanh.

Chay:   python so_sanh_3_model.py trantest.mp4

Tao ra trong ket_qua/:
    <ten>_random_forest.mp4   video + heatmap cua rieng Random Forest
    <ten>_cnn.mp4             video + heatmap cua rieng CNN
    <ten>_unet.mp4            video + heatmap cua rieng U-Net
    <ten>_so_sanh.mp4         video chung: 1 khung hinh voi 3 cham mau khac nhau,
                              3 heatmap canh nhau, va bang so lieu cap nhat theo thoi gian

Video xuat ra 30 khung/giay cho muot, du model chi doan 5 lan moi giay: giua 2 lan doan,
cham truot dan tu diem cu sang diem moi (giong chay_video.py). Neu ghi moi lan doan mot
khung thi video chi co 5 fps va giat.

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
FPS_RA = 30                     # so khung/giay cua video xuat ra, doi bang tham so thu 2
#   python so_sanh_3_model.py video.mp4        -> 30 fps, muot nhat, file nang nhat
#   python so_sanh_3_model.py video.mp4 15     -> 15 fps, file nhe di mot nua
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


def main(video, fps_ra_yc=FPS_RA):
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
    buoc_doan = max(1, round(fps / FPS))        # 30 fps: cu 6 khung doan 1 lan
    fps_ra = min(float(fps_ra_yc), fps)
    buoc_hien = max(1, round(fps / fps_ra))     # khung nao duoc ghi vao video
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    # Khong dung avc1/H.264: may nay thieu thu vien OpenH264 nen no ghi gan nhu
    # khong nen (133 KB moi khung, gap 5 lan mp4v). Neu may co ffmpeg thi avc1 tot hon.

    diem = [[] for _ in models]
    hm = [thu(draw_heatmap([]), CAO) for _ in models]
    truoc_met = [None] * len(models)
    toc_do = ["-"] * len(models)
    bo = [0] * len(models)
    rieng = [None] * len(models)
    chung = None
    xet = canh_canh = 0
    t0 = time.perf_counter()
    i = 0
    truoc = None            # ket qua lan doan truoc: list (gx, gy) hoac None neu can canh
    hm_cu = list(hm)        # anh heatmap tai lan doan truoc
    bang_cu = None          # du lieu bang tai lan doan truoc
    phim = []               # cac khung hinh tu lan doan truoc den gio

    def ghi(khung_goc, phan, truoc_p, nay_p, giay_hien):
        """Ghi mot khung vao ca 4 video. phan = 0 la dung o lan doan truoc, 1 la lan doan nay."""
        nonlocal chung
        anh_chung = khung_goc.copy()
        anh_rieng = [khung_goc.copy() for _ in models]
        if truoc_p is None:
            for a in [anh_chung] + anh_rieng:
                cv2.putText(a, "BO: can canh / replay", (16, 34), F, 0.8,
                            (60, 60, 255), 2, cv2.LINE_AA)
        else:
            for k, (ten, _, mau) in enumerate(models):
                if truoc_p[k] is None:
                    continue
                x, y = truoc_p[k]
                if nay_p is not None and nay_p[k] is not None:   # truot dan sang diem moi
                    x += (nay_p[k][0] - x) * phan
                    y += (nay_p[k][1] - y) * phan
                for a in (anh_chung, anh_rieng[k]):
                    cv2.circle(a, (round(x), round(y)), 11, mau, 3, cv2.LINE_AA)
        for k in range(len(models)):
            hinh = np.hstack([thu(anh_rieng[k], CAO), hm_cu[k]])
            if rieng[k] is None:
                rieng[k] = cv2.VideoWriter(str(RA / f"{video.stem}_{MODEL[k][1]}.mp4"),
                                           fourcc, fps_ra, hinh.shape[1::-1])
            rieng[k].write(hinh)
        anh_v = thu(anh_chung, CAO)
        tren = np.hstack([anh_v] + hm_cu)
        for k, (ten, _, mau) in enumerate(models):
            x0 = anh_v.shape[1] + sum(h.shape[1] for h in hm_cu[:k])
            cv2.rectangle(tren, (x0, 0), (x0 + hm_cu[k].shape[1] - 1, CAO - 1), mau, 3)
            cv2.putText(tren, ten, (x0 + 10, 30), F, 0.62, mau, 2, cv2.LINE_AA)
        hinh = np.vstack([tren, ve_bang(tren.shape[1], giay_hien, bang_cu, canh_canh, xet)])
        if chung is None:
            chung = cv2.VideoWriter(str(RA / f"{video.stem}_so_sanh.mp4"), fourcc, fps_ra,
                                    hinh.shape[1::-1])
        chung.write(hinh)

    print(f"4/4 Chay 3 model, xuat video {fps_ra:.0f} khung/giay...", flush=True)
    while cap.grab():
        la_doan = i % buoc_doan == 0
        la_hien = i % buoc_hien == 0
        if not (la_doan or la_hien):
            i += 1
            continue
        ok, khung = cap.retrieve()
        if not ok:
            i += 1
            continue
        giay = i / fps

        if la_doan:
            xet += 1
            dung_goc = frame_score(khung, H) >= KHOP_SAN
            nay, trang_thai = None, []
            if dung_goc:
                anh = tien_xu_ly(khung, nen, kc)      # ca 3 model dung CHUNG anh nay
                nay = []
                for k, (ten, predict, mau) in enumerate(models):
                    x, y, tin = predict(anh)
                    gx, gy = cat_sang_goc(x, y, kc)
                    if tin >= TIN_CAY:
                        nay.append((gx, gy))
                        diem[k].append((gx, gy))
                        met = image_to_court(H, [(gx, gy)])[0]
                        if truoc_met[k] is not None and giay - truoc_met[k][2] < 0.35:
                            d = np.hypot(met[0] - truoc_met[k][0], met[1] - truoc_met[k][1])
                            toc_do[k] = f"{d / (giay - truoc_met[k][2]):.1f} m/s"
                        else:
                            toc_do[k] = "-"
                        truoc_met[k] = (met[0], met[1], giay)
                        vi_tri = f"{met[0]:.2f}, {met[1]:.2f}"
                        if len(diem[k]) % 5 == 1:
                            hm[k] = thu(draw_heatmap(image_to_court(H, diem[k])), CAO)
                    else:
                        nay.append(None)
                        bo[k] += 1
                        vi_tri, toc_do[k] = "- bo -", "-"
                    trang_thai.append((ten, mau, [vi_tri, f"{tin:.2f}", toc_do[k],
                                                  str(len(diem[k])), str(bo[k])]))
            else:
                canh_canh += 1
                for k, (ten, _, mau) in enumerate(models):
                    trang_thai.append((ten, mau, ["-", "-", "-", str(len(diem[k])), str(bo[k])]))

            if bang_cu is not None and phim:          # ghi doan phim nam giua 2 lan doan
                for j, (kh, gi) in enumerate(phim):
                    ghi(kh, j / len(phim), truoc, nay, gi)
            truoc, bang_cu, hm_cu = nay, trang_thai, list(hm)
            phim = []
            if xet % 200 == 0:
                print(f"   {xet} lan doan, {time.perf_counter()-t0:.0f}s", flush=True)

        if la_hien and bang_cu is not None:
            phim.append((khung, giay))
        i += 1

    if bang_cu is not None and phim:                  # doan cuoi, khong co diem de truot toi
        for j, (kh, gi) in enumerate(phim):
            ghi(kh, 0.0, truoc, None, gi)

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
    main(sys.argv[1] if len(sys.argv) > 1 else "trantest.mp4",
         sys.argv[2] if len(sys.argv) > 2 else FPS_RA)
