"""Buoc 1: doc nhan tu ban xuat Roboflow (dang COCO), chia lai theo TRAN.

Vi sao phai chia lai: Roboflow tu chia ngau nhien 70/20/10, lam anh cua cung mot
tran nam o ca train lan test. Anh trong mot tran rat giong nhau nen diem so se
cao gia. Ta bo qua cach chia cua Roboflow va chia theo ten file.

Chay:  python xu_ly_anh/buoc1_doc_nhan.py
Tao ra: du_lieu/nhan.csv
"""
import csv
import json
import re
from pathlib import Path

GOC = Path(__file__).resolve().parent.parent
XUAT = GOC / "du_lieu" / "export" / "giai_nen"

# Moi tran nhan biet bang mot chuoi con trong ten anh.
# Ten file moi noi moi khac: cho co dau cach, cho thanh dau gach ngang,
# dau ngoac co khi bi bo. Nen ta "chuan hoa" truoc khi so: ha chu thuong va
# doi moi ky tu khong phai chu/so thanh dau gach ngang.
# Thu tu quan trong: tran02 phai xet truoc tran03, vi ten tran02 cung chua
# "Shi Yu Qi".
TRAN = [
    ("tran02", "denmark-open-2025"),
    ("tran01", "alwi-farhan"),
    ("tran03", "shi-yu-qi-chn-vs-kunlavut"),
    ("tran04", "kunlavut-vitidsarn-tha-vs-christo-popov"),
    ("tran05", "videoplayback"),
    ("tran06", "christo-popov-fra-vs-jonatan-christie"),
    ("tran07", "lee-zii-jia-vs-viktor-axelsen"),
    ("tran08", "kento-momota"),
]
TAP = {"tran01": "train", "tran02": "train", "tran03": "train", "tran04": "train",
       "tran05": "train", "tran06": "val", "tran07": "test", "tran08": "test"}


def chuan_hoa(ten):
    """"Men's Singles - Alwi Farhan (INA)..." -> "men-s-singles-alwi-farhan-ina..." """
    return re.sub(r"[^a-z0-9]+", "-", ten.lower())


def ma_tran(ten_goc):
    """Ten file -> ma tran. Khong khop tran nao thi bao loi ngay."""
    ten = chuan_hoa(ten_goc)
    for ma, dau_hieu in TRAN:
        if dau_hieu in ten:
            return ma
    raise ValueError(f"Khong biet anh nay thuoc tran nao: {ten_goc}")


def doc_mot_thu_muc(thu_muc):
    """Doc _annotations.coco.json -> danh sach dong."""
    d = json.loads((thu_muc / "_annotations.coco.json").read_text(encoding="utf-8"))
    # category_id cua class 'point'
    id_point = [c["id"] for c in d["categories"] if c["name"] == "point"][0]

    # Gom nhan theo anh. Moi anh dang le chi co 1 nhan.
    nhan_cua_anh = {}
    for a in d["annotations"]:
        if a["category_id"] != id_point:
            continue
        nhan_cua_anh.setdefault(a["image_id"], []).append(a["bbox"])

    dong = []
    for im in d["images"]:
        hop = nhan_cua_anh.get(im["id"], [])
        ten_goc = im["extra"]["name"]
        if len(hop) == 0:
            x = y = ""          # anh Null: can canh, replay, hoac khong thay A
        else:
            # COCO bbox = [x_goc_trai, y_goc_tren, rong, cao]  -> lay TAM khung
            xg, yg, r, c = hop[0]
            x, y = round(xg + r / 2, 1), round(yg + c / 2, 1)
        dong.append({
            "tran": ma_tran(ten_goc),
            "tap": TAP[ma_tran(ten_goc)],
            "duong_dan": str((thu_muc / im["file_name"]).relative_to(GOC)).replace("\\", "/"),
            "ten_goc": ten_goc,
            "rong_anh": im["width"],
            "cao_anh": im["height"],
            "x": x,
            "y": y,
            "so_nhan": len(hop),
        })
    return dong


if __name__ == "__main__":
    tat_ca = []
    for ten in ["train", "valid", "test"]:          # gop ca 3 roi chia lai
        tat_ca += doc_mot_thu_muc(XUAT / ten)
    tat_ca.sort(key=lambda d: (d["tran"], d["ten_goc"]))

    ra = GOC / "du_lieu" / "nhan.csv"
    with open(ra, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(tat_ca[0].keys()))
        w.writeheader()
        w.writerows(tat_ca)

    # Bang kiem tra: so anh, so anh Null, kich thuoc anh cua tung tran
    print(f"Tong: {len(tat_ca)} anh  ->  {ra}")
    print(f"{'tran':8} {'tap':6} {'so anh':>7} {'co nhan':>8} {'Null':>6} {'nhieu nhan':>11}  kich thuoc")
    for ma, _ in sorted(TRAN):
        d = [r for r in tat_ca if r["tran"] == ma]
        co = [r for r in d if r["x"] != ""]
        nhieu = [r for r in d if r["so_nhan"] > 1]
        kt = sorted({(r["rong_anh"], r["cao_anh"]) for r in d})
        print(f"{ma:8} {TAP[ma]:6} {len(d):7} {len(co):8} {len(d)-len(co):6} {len(nhieu):11}  {kt}")
    for tap in ["train", "val", "test"]:
        print(f"{tap:6}: {sum(1 for r in tat_ca if r['tap'] == tap)} anh")
