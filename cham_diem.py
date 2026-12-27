"""Cham diem model bang MET, khong bang pixel. Phan cua Tu.

Vi sao phai doi sang met: mot pixel o gan luoi ung voi quang duong dai hon mot pixel
o cuoi san gan (phoi canh). Neu cham bang pixel thi model doan sai o gan luoi se bi
cham diem nhe hon thuc te. Ca ba nhom (U-Net, CNN, Random Forest) phai dung cung
ham nay thi so lieu moi so sanh duoc.

Tu kiem tra:  python cham_diem.py
"""
import json
import os
import sys
from pathlib import Path

import cv2
import numpy as np

GOC = Path(__file__).resolve().parent
sys.path.insert(0, str(GOC / "xu_ly_anh"))
sys.path.insert(0, str(GOC))
from buoc4_cat_san import cat_sang_goc, tinh_khung_cat          # noqa: E402
from tim_san import CORNERS, project                            # noqa: E402

# Noi de cac file tranNN.npz (ket qua buoc4_cat_san.py). Tren Colab du lieu nam o
# Google Drive, nen cho phep doi bang bien moi truong, khoi phai sua code:
#     os.environ["THU_MUC_DL"] = "/content/drive/MyDrive/heatmap_data"
THU_MUC_DL = Path(os.environ.get("THU_MUC_DL", "Data"))

TEN_GOC = ["tren_trai", "tren_phai", "duoi_phai", "duoi_trai"]
NGUONG_M = 0.5          # "doan dung" = sai duoi 0,5 m


def _goc_san():
    return json.loads((GOC / "goc_san.json").read_text(encoding="utf-8"))


def chuan_bi_nhe(ten):
    """H va khung cat cua mot tran, chi can goc_san.json.

    Khac `chuan_bi` trong buoc4_cat_san.py: ham do doc them anh san trong trong
    du_lieu/nen/ chi de lay KICH THUOC anh goc. Kich thuoc do da nam san trong
    goc_san.json roi, nen o day khong can file anh. Nho vay cham diem duoc ngay
    ca khi tren may chi co thu muc Data/ ma khong co du_lieu/nen/.
    """
    g = _goc_san()[ten]
    rong, cao = g["kich_thuoc"]
    H = cv2.getPerspectiveTransform(CORNERS, np.float32([g[t] for t in TEN_GOC]))
    return H, tinh_khung_cat(H, rong, cao)


def sang_met(ten, diem):
    """diem: (N, 2) pixel tren ANH DA CAT -> (N, 2) met tren san.

    Hai buoc: anh da cat -> anh goc (cat_sang_goc), roi anh goc -> met (H nghich dao).
    """
    H, khung_cat = chuan_bi_nhe(ten)
    diem = np.atleast_2d(np.asarray(diem, np.float64))
    x, y = cat_sang_goc(diem[:, 0], diem[:, 1], khung_cat)
    return project(np.linalg.inv(H), np.stack([x, y], axis=1))


def bang_diem(ten, doan, nhan):
    """doan va nhan: (N, 2) pixel tren anh da cat. Tra ve cac chi so o muc 6 claude.md."""
    sai = np.linalg.norm(sang_met(ten, doan) - sang_met(ten, nhan), axis=1)
    return {"so_anh": len(sai),
            "trung_vi_m": float(np.median(sai)),
            "trung_binh_m": float(sai.mean()),
            "ti_le_duoi_0_5m": float((sai < NGUONG_M).mean()),
            "xau_nhat_m": float(sai.max())}


def in_bang(ten, bd):
    print(f"  {ten:8} {bd['so_anh']:5} anh | trung vi {bd['trung_vi_m']:.3f} m | "
          f"trung binh {bd['trung_binh_m']:.3f} m | duoi 0,5 m: {bd['ti_le_duoi_0_5m']:.1%} | "
          f"xau nhat {bd['xau_nhat_m']:.2f} m")


if __name__ == "__main__":
    print("Phep thu: gia vo doan lech 3 pixel sang phai so voi nhan that.")
    print("(BAN_GIAO.md muc 2 noi tran06 phai ra 0.066 m va 100%)")
    for ten in ["tran01", "tran06"]:
        d = np.load(THU_MUC_DL / f"{ten}.npz")
        lay = d["dung"] & ~np.isnan(d["nhan"][:, 0])
        nhan = d["nhan"][lay]
        in_bang(ten, bang_diem(ten, nhan + [3, 0], nhan))

    print("\nPhep thu 2: doan dung het -> sai so phai bang 0.")
    d = np.load(THU_MUC_DL / "tran06.npz")
    nhan = d["nhan"][d["dung"] & ~np.isnan(d["nhan"][:, 0])]
    in_bang("tran06", bang_diem("tran06", nhan, nhan))

    print("\nPhep thu 3: 1 pixel tren anh da cat bang bao nhieu met?")
    for ten in ["tran01", "tran06"]:
        a = sang_met(ten, [[160, 20], [161, 20]])        # sat luoi
        b = sang_met(ten, [[160, 180], [161, 180]])      # sat vach cuoi gan
        print(f"  {ten}: gan luoi {np.linalg.norm(a[1] - a[0]):.4f} m/px | "
              f"cuoi san gan {np.linalg.norm(b[1] - b[0]):.4f} m/px")
