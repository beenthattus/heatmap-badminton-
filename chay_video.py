"""Video -> heatmap vung hoat dong cua VDV A (nguoi o nua san gan camera).

Chay:    bam nut Run (dung video ghi o dong VIDEO), hoac  python chay_video.py video/2.mp4
         Chuong trinh se hoi chon model nao trong 3 model cua nhom.
         Muon bo qua cau hoi thi ghi them so:  python chay_video.py video/2.mp4 1
Hien:    cua so gom video dang bam chan A | heatmap ve dan theo tung khung
         Cham xanh = dung, cham do = bo vi model khong chac.
         Phim q hoac nut X: tat cua so, chuong trinh van chay not (nhanh hon vi khoi cho).
Tao ra:  ket_qua/2_heatmap.png     heatmap cuoi cung
         ket_qua/2_kiem_tra.mp4    video y het nhung gi hien tren cua so

Vi sao video muot: model chi doan 5 lan moi giay (du cho heatmap), nhung cua so hien toi
30 khung moi giay. Giua 2 lan doan, cham truot dan tu diem cu sang diem moi. Viec tinh chay
ngam (mot "luong" rieng) va di truoc vai giay, nen phan hien khong phai dung lai cho.

Cac buoc: tim goc san -> tao san trong -> voi moi khung: tru nen, cat nua san gan,
model doan chan A -> doi ve anh goc -> doi sang met -> loc quy dao -> ve heatmap.
"""
import importlib
import sys
import time
from pathlib import Path
from queue import Queue
from threading import Thread

import cv2
import numpy as np

GOC = Path(__file__).resolve().parent
sys.path[:0] = [str(GOC / "xu_ly_anh"), str(GOC / "random_forest"), str(GOC / "cnn")]
from buoc2_tim_goc import FPS, KHOP_SAN, SO_KHUNG, ghi_anh, lay_khung, tim_goc_quay
from buoc3_tru_nen import SO_ANH, tao_nen
from buoc4_cat_san import CAO, RONG, cat_sang_goc, tien_xu_ly, tinh_khung_cat
from heatmap_bev import draw_heatmap, image_to_court
from loc_quy_dao import co_vdv_trong_san, loc_quy_dao, tao_mat_na_san, trong_vung_thi_dau
from tim_san import frame_score

# Ba model cua nhom. Ca ba deu co ham predict(anh) -> x, y, do_tin_cay giong het nhau
# (claude.md muc 6), nen doi model chi la doi cho lay ham predict, khong phai sua gi them.
MODEL = {
    "1": ("U-Net", "predict_unet"),
    "2": ("CNN", "predict_cnn"),
    "3": ("Random Forest", "random_forest"),
}

VIDEO = GOC / "video" / "2.mp4"          # <-- doi ten video o day neu dung nut Run
RA = GOC / "ket_qua"
CUA_SO = "Bam chan A | Heatmap (q: tat cua so)"
CAO_HIEN = 640                          # chieu cao cua so, pixel
DEM_TRUOC = 60                          # tinh truoc toi da 60 khung hinh (khoang 2 giay)
# Do tren tran06, 07, 08 voi ban model chua hoc 3 tran nay: giu cac anh co do tin cay
# tu 0.5 thi con 87% so anh, nhung ti le anh lech qua 30 px giam tu 10.2% xuong 0.7%.
TIN_CAY = 0.5


def chon_model(so=None):
    """Hien 3 lua chon, tra ve ham predict cua model nguoi dung chon.

    so = None thi hoi; dua san so (vi du "1") thi chay thang, de con chay tu dong duoc.
    """
    if so is None:
        print("\nChon model:")
        for k, (ten, _) in MODEL.items():
            print(f"  {k}. {ten}")
        try:
            so = input("Nhap so roi bam Enter (de trong = 1, U-Net chinh xac nhat): ").strip()
        except EOFError:        # chay tu dong, khong co ai go phim
            so = ""
        so = so or "1"
    if so not in MODEL:
        raise SystemExit(f"LOI: '{so}' khong hop le. Chi nhan 1, 2 hoac 3.")
    ten, ten_module = MODEL[so]
    print(f"Model: {ten}\n")
    return importlib.import_module(ten_module).predict


def thu_cao(anh):
    """Dua anh ve cung chieu cao CAO_HIEN de ghep canh nhau. Be rong lam chan cho file video."""
    rong = round(anh.shape[1] * CAO_HIEN / anh.shape[0] / 2) * 2
    return cv2.resize(anh, (rong, CAO_HIEN), interpolation=cv2.INTER_AREA)


def tinh(video, H, nen, hang_doi, kq, predict):
    """Chay ngam: doan vi tri A, ghep hinh video | heatmap, bo vao hang_doi cho phan hien lay ra."""
    cao, rong = nen.shape[:2]
    khung_cat = tinh_khung_cat(H, rong, cao)
    mask_san = tao_mat_na_san(H, khung_cat, (CAO, RONG))
    cap = cv2.VideoCapture(str(video))
    fps = cap.get(cv2.CAP_PROP_FPS)
    buoc_doan = max(1, round(fps / FPS))        # video 30 khung/giay: cu 6 khung doan 1 lan
    buoc_hien = max(1, round(fps / 30))         # hien toi da khoang 30 khung/giay
    ra = cv2.VideoWriter()
    heatmap = thu_cao(draw_heatmap([]))         # luc dau la san trong, chua co mau
    truoc, doan_phim, i = None, [], 0           # truoc = lan doan truoc; doan_phim = khung tu luc do
    while cap.grab():
        ok, khung = cap.retrieve() if i % buoc_doan == 0 or i % buoc_hien == 0 else (False, None)
        if ok and i % buoc_doan == 0:
            kq["xet"] += 1
            nay = None                          # None = can canh, replay: bo
            if frame_score(khung, H) >= KHOP_SAN:
                kq["dung_goc"] += 1
                anh_cat = tien_xu_ly(khung, nen, khung_cat)
                if not co_vdv_trong_san(anh_cat, mask_san):
                    # VDV da di ra ngoai san -> san trong, khong chay model, khong track
                    kq["ngoai_san"] += 1
                    nay = (None, None, 0.0, i / fps)
                else:
                    x, y, tin_cay = predict(anh_cat)
                    x, y = cat_sang_goc(x, y, khung_cat)                # anh da cat -> anh goc
                    xm, ym = image_to_court(H, [(x, y)])[0]
                    if not trong_vung_thi_dau(float(xm), float(ym)):
                        # Toa do nam o 2 vung ngoai bien san / ngoai vach cuoi -> khong track
                        kq["ngoai_san"] += 1
                        nay = (None, None, 0.0, i / fps)
                    else:
                        nay = (x, y, tin_cay, i / fps)
            if truoc and nay:                   # hien doan phim nam giua 2 lan doan
                for k, anh in enumerate(doan_phim):
                    hinh = np.hstack([ve_cham(anh, truoc, nay, k / len(doan_phim), CAO_HIEN / cao), heatmap])
                    if not ra.isOpened():       # gio moi biet kich thuoc de mo file
                        ra.open(str(RA / f"{video.stem}_kiem_tra.mp4"), cv2.VideoWriter_fourcc(*"mp4v"),
                                fps / buoc_hien, hinh.shape[1::-1])
                    ra.write(hinh)
                    hang_doi.put((hinh, buoc_hien / fps))           # hang day thi tu dung cho
            if nay and nay[0] is not None and nay[2] >= TIN_CAY:
                kq["diem_px"].append(nay)                           # luu du (x, y, tin_cay, giay) de loc quy dao
                if len(kq["diem_px"]) % 5 == 1:                     # ve lai heatmap moi 5 diem (khong loc o day)
                    heatmap = thu_cao(draw_heatmap(image_to_court(H, [d[:2] for d in kq["diem_px"]])))
            truoc, doan_phim = nay, []
        if ok and truoc and i % buoc_hien == 0:
            doan_phim.append(thu_cao(khung))
        i += 1
    cap.release()
    ra.release()
    kq["xong"] = True


def ve_cham(anh, truoc, nay, phan, ti_le):
    """Ve cham chan A. phan = 0 la dung o lan doan truoc, gan 1 la sap toi lan doan nay."""
    x, y, tin_cay, giay = truoc
    if x is None:                               # VDV ngoai vung thi dau -> khong ve cham track
        cv2.putText(anh, f"{giay:.1f}s  ngoai vung thi dau", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 220, 255), 2)
        return anh
    chac = tin_cay >= TIN_CAY
    if chac and nay[0] is not None and nay[2] >= TIN_CAY:   # ca 2 lan deu trong san va chac chan thi truot dan
        x, y = x + (nay[0] - x) * phan, y + (nay[1] - y) * phan
    mau = (0, 255, 0) if chac else (0, 0, 255)
    cv2.circle(anh, (round(x * ti_le), round(y * ti_le)), 8, mau, 3, cv2.LINE_AA)
    cv2.putText(anh, f"{giay:.1f}s  tin cay {tin_cay:.2f}", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, mau, 2)
    return anh


def cho_phim(giay):
    """Cho mot chut, dong thoi nghe ban phim. False = nguoi dung da tat cua so."""
    phim = cv2.waitKey(max(1, round(giay * 1000)))
    if phim == ord("q") or cv2.getWindowProperty(CUA_SO, cv2.WND_PROP_VISIBLE) < 1:
        cv2.destroyAllWindows()
        return False
    return True


def main(video, so_model=None):
    predict = chon_model(so_model)      # hoi ngay dau, de khong mat cong cho roi moi bao loi

    # 1. Tim goc san, roi tao anh san trong tu cac khung dung goc quay
    print("1/3 Tim goc san...", flush=True)
    H, phieu = tim_goc_quay(lay_khung(video, SO_KHUNG))
    if H is None:
        raise SystemExit("LOI: khong tim thay san trong video")
    print("2/3 Tao anh san trong...", flush=True)
    tot = [k for k in lay_khung(video, SO_ANH) if frame_score(k, H) >= KHOP_SAN]
    if not tot:
        raise SystemExit("LOI: khong co khung nao dung goc quay")
    nen = tao_nen(tot)

    # 2. Luong ngam tinh, chuong trinh chinh lay hinh trong hang doi ra hien
    print("3/3 Doan vi tri A tren tung khung...", flush=True)
    RA.mkdir(exist_ok=True)
    hang_doi, hien = Queue(DEM_TRUOC), True
    kq = {"diem_px": [], "xet": 0, "dung_goc": 0, "ngoai_san": 0, "xong": False}
    luong = Thread(target=tinh, args=(video, H, nen, hang_doi, kq, predict), daemon=True)
    luong.start()
    while luong.is_alive() and not hang_doi.full():      # doi tinh truoc mot it roi moi hien
        time.sleep(0.05)
    den_luc = time.perf_counter()
    while luong.is_alive() or not hang_doi.empty():
        if hang_doi.empty():
            if hien:                    # doi tinh them, cua so van phan hoi chuot va phim
                hien = cho_phim(0.005)
            else:
                time.sleep(0.005)
            continue
        hinh, lau = hang_doi.get()
        if hien:
            den_luc = max(den_luc, time.perf_counter() - lau) + lau    # tre thi bo qua, khong chay bu
            cv2.imshow(CUA_SO, hinh)
            hien = cho_phim(den_luc - time.perf_counter())      # cho cho dung toc do that
    if not kq["xong"]:
        raise SystemExit("LOI: phan tinh bi dung giua chung, xem dong loi o tren")
    diem_px, xet, dung_goc, ngoai_san = kq["diem_px"], kq["xet"], kq["dung_goc"], kq["ngoai_san"]
    if not diem_px:
        raise SystemExit("LOI: khong co khung nao model du chac chan")
    diem_loc, tk = loc_quy_dao(diem_px, H)
    if not diem_loc:
        raise SystemExit("LOI: khong con diem nao sau khi loc quy dao")
    heatmap = draw_heatmap([(d[0], d[1]) for d in diem_loc])

    # 3. Luu heatmap cuoi cung, ghi kem ti le khung dung duoc
    chu = np.full((60, heatmap.shape[1], 3), 255, np.uint8)
    cv2.putText(chu, f"Dung {len(diem_loc)}/{xet} khung ({len(diem_loc) / xet:.0%})", (15, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 0), 2, cv2.LINE_AA)
    ghi_anh(RA / f"{video.stem}_heatmap.png", np.vstack([heatmap, chu]))

    print(f"\nTong so khung da xet      : {xet}")
    print(f"Bo, can canh hoac replay  : {xet - dung_goc}")
    print(f"Bo, VDV ngoai vung san    : {ngoai_san}")
    print(f"Bo, model khong chac      : {dung_goc - ngoai_san - len(diem_px)}")
    print(f"So doan cat ra            : {tk['so_doan']} (dai nhat {tk['do_dai_max']}, "
          f"ngan nhat {tk['do_dai_min']}, 1 diem: {tk['so_doan_1_diem']})")
    print(f"Bo, quy dao vo ly         : {tk['so_bo']} ({tk['so_bo'] / len(diem_px):.1%})")
    print(f"Dung de ve heatmap        : {len(diem_loc)}/{xet} ({len(diem_loc) / xet:.0%})")
    print("Mo ket qua trong", RA)
    if hien:
        print("Bam phim bat ky tren cua so de dong.")
        while cv2.waitKey(200) < 0 and cv2.getWindowProperty(CUA_SO, cv2.WND_PROP_VISIBLE) >= 1:
            pass
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else VIDEO,
         sys.argv[2] if len(sys.argv) > 2 else None)
