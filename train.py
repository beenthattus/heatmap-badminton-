"""Train U-Net. Phan cua Tu.

    python train.py thu              HOC THUOC 20 anh. Phep thu bat buoc truoc khi train
                                    that: khong thuoc noi 20 anh thi code co loi.
    python train.py that            Train that, 60 vong, CO duong noi tat.
    python train.py that 3          Train that nhung chi 3 vong, de thu code cho nhanh.
    python train.py that 60 khong   Train that, KHONG co duong noi tat (de so sanh).
    python train.py ve              Ve anh kiem tra augmentation bang mat.

Chia tap theo tran, khong tron ngau nhien (claude.md muc 4):
    train  tran01-05 (tran05 lay cach mot anh)   1.207 anh
    val    tran06                                  246 anh
    test   tran07-08  CHUA DUOC MO                 276 anh
"""
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch

from cham_diem import THU_MUC_DL as THU_MUC, bang_diem, in_bang
from unet import CAO, RONG, UNet, dua_vao_model, lay_diem, mat_mat, tao_dap_an

RA_MODEL = Path("model_da_train")
# (ten tran, buoc nhay). tran05 lay cach mot anh vi 491 anh cua no qua giong nhau,
# de keo model thien ve mot tran (claude.md muc 4).
TRAN_TRAIN = [("tran01", 1), ("tran02", 1), ("tran03", 1), ("tran04", 1), ("tran05", 2)]
TRAN_VAL = "tran06"
LO = 32                                     # batch: so anh xem mot luot truoc khi chinh


def giu_may_thuc():
    """Yeu cau Windows KHONG ngu trong luc train. Tu bo khi tien trinh ket thuc.

    Lan train truoc chet vi may ngu: vong 18 "mat" 24.777 giay (6,9 tieng) trong khi
    cac vong khac chi 112-165 giay. Dong ho van chay trong luc tien trinh bi treo.
    Cach nay chi xin trong luc chay, khong doi cai dat he thong cua may, nen khong
    phai nho tat di sau khi xong.
    KHONG chong duoc viec gap man hinh laptop - cai do la chinh sach rieng cua Windows.
    """
    if sys.platform != "win32":
        return
    import ctypes
    ES_CONTINUOUS, ES_SYSTEM_REQUIRED = 0x80000000, 0x00000001
    if ctypes.windll.kernel32.SetThreadExecutionState(ES_CONTINUOUS | ES_SYSTEM_REQUIRED):
        print("Da yeu cau Windows khong ngu trong luc train (man hinh van duoc tat).")
    else:
        print("CANH BAO: khong xin duoc. May co the ngu va lam chet train.")


def doc_tran(ten, buoc=1):
    """Doc 1 tran -> (anh, nhan), chi gom anh DUNG DUOC va CO NHAN.

    Bo anh dung=False (sai goc quay, hoac nhan nam ngoai vung cat) va anh Null (nhan NaN).
    """
    d = np.load(THU_MUC / f"{ten}.npz")
    lay = d["dung"] & ~np.isnan(d["nhan"][:, 0])
    return d["anh"][lay][::buoc], d["nhan"][lay][::buoc]


def doc_train():
    """Gop 5 tran train thanh mot bo."""
    phan = [doc_tran(t, b) for t, b in TRAN_TRAIN]
    return np.concatenate([p[0] for p in phan]), np.concatenate([p[1] for p in phan])


def lam_nhieu(anh, nhan, rng):
    """Augmentation: lam bien dang anh mot chut de model khong hoc thuoc long.

    Model chi thay 1.207 anh cua 5 tran. Neu dua y nguyen thi no se thuoc long 5 tran do
    va gap tran la thi hong. Lam bien dang nhe moi vong -> moi vong model thay mot bo
    anh hoi khac -> buoc no hoc DAC DIEM cua nguoi, khong phai hoc thuoc tung anh.

    Ba kieu, theo claude.md muc 7:
      1. Lat ngang       - san doi xung trai phai nen lat van hop le. PHAI lat ca nhan.
      2. Dich va phong   - camera moi tran dat hoi khac nhau. PHAI doi ca nhan.
      3. Doi sang        - anh sang toi khac nhau tuy giai dau. CHI doi kenh xam:
                           kenh 1 la HIEU SO voi san trong, cong them do sang vao do
                           la sai y nghia cua no.
    """
    x, y = float(nhan[0]), float(nhan[1])

    if rng.random() < 0.5:                                      # 1. lat ngang
        anh = np.ascontiguousarray(anh[:, ::-1])
        x = RONG - 1 - x
    else:
        anh = anh.copy()

    ty_le = rng.uniform(0.95, 1.05)                             # 2. dich va phong nhe
    dx = rng.uniform(-0.04, 0.04) * RONG
    dy = rng.uniform(-0.04, 0.04) * CAO
    M = np.float32([[ty_le, 0, dx + (1 - ty_le) * RONG / 2],
                    [0, ty_le, dy + (1 - ty_le) * CAO / 2]])
    x2, y2 = M[0, 0] * x + M[0, 2], M[1, 1] * y + M[1, 2]
    if 0 <= x2 < RONG and 0 <= y2 < CAO:        # nhan van trong anh thi moi doi
        anh = cv2.warpAffine(anh, M, (RONG, CAO), flags=cv2.INTER_LINEAR, borderValue=0)
        x, y = x2, y2

    if rng.random() < 0.5:                                      # 3. doi sang, chi kenh 0
        anh[:, :, 0] = np.clip(anh[:, :, 0].astype(np.int16)
                               + rng.integers(-30, 31), 0, 255).astype(np.uint8)
    return anh, np.float32([x, y])


def sai_so_pixel(ban_do, nhan):
    """Khoang cach giua diem model doan va nhan that, tinh bang pixel tren anh da cat."""
    doan = np.array([lay_diem(b)[:2] for b in ban_do], np.float32)
    return np.linalg.norm(doan - nhan, axis=1)


def doan_het(model, anh, thiet_bi):
    """Chay model tren toan bo mot bo anh, chia lo cho do ton bo nho."""
    model.eval()
    ra = []
    with torch.no_grad():
        for i in range(0, len(anh), LO):
            x = dua_vao_model(anh[i:i + LO]).to(thiet_bi)
            ra.append(model(x).cpu().numpy())
    return np.concatenate(ra)


def ve_kiem_tra(so_anh=8):
    """Ve anh kiem tra BANG MAT: anh goc | anh da lam nhieu, cham do = nhan.

    Cham do phai nam dung chan A o CA HAI cot. Lech o cot phai = augmentation
    doi anh ma quen doi nhan -> model se hoc sai ma khong bao loi gi.
    """
    anh, nhan = doc_train()
    rng = np.random.default_rng(7)
    hang = []
    for i in np.linspace(0, len(anh) - 1, so_anh).astype(int):
        a2, n2 = lam_nhieu(anh[i], nhan[i], rng)
        o = []
        for a, n in ((anh[i], nhan[i]), (a2, n2)):
            v = cv2.cvtColor(a[:, :, 0], cv2.COLOR_GRAY2BGR)
            cv2.circle(v, np.round(n).astype(int).tolist(), 4, (0, 0, 255), -1)
            o.append(cv2.copyMakeBorder(v, 2, 2, 2, 2, cv2.BORDER_CONSTANT, value=(255, 255, 255)))
        hang.append(np.hstack(o))
    ra = Path("du_lieu") / "kiem_tra" / "augment.jpg"
    ra.parent.mkdir(exist_ok=True, parents=True)
    cv2.imencode(".jpg", np.vstack(hang))[1].tofile(str(ra))
    print(f"Da ve {so_anh} cap (goc | da lam nhieu) vao {ra}")
    print("Nhin: cham do phai nam dung chan A o CA HAI cot.")


# ------------------------------------------------------------------ phep thu
def hoc_thuoc(so_anh=20, so_vong=120, lr=1e-3):
    """Bat model hoc di hoc lai DUNG 20 anh, xem no co thuoc duoc khong.

    Day KHONG phai train that. Muc dich: bat loi code.
    Khong dung augmentation va khong co val, vi o day ta CO TINH cho model hoc thuoc long.
    Hoc thuoc la dieu xau khi train that, nhung o phep thu nay la dau hieu TOT.
    """
    anh, nhan = doc_tran("tran01")
    anh, nhan = anh[:so_anh], nhan[:so_anh]
    x = dua_vao_model(anh)
    y = torch.from_numpy(tao_dap_an(nhan))
    print(f"Hoc thuoc {len(x)} anh cua tran01. Dau vao {tuple(x.shape)}, dap an {tuple(y.shape)}")

    model = UNet(noi_tat=True)
    toi_uu = torch.optim.Adam(model.parameters(), lr=lr)
    print(f"{'vong':>5}{'mat mat':>12}{'sai so trung vi (px)':>22}{'sai so lon nhat':>18}")
    t0 = time.perf_counter()
    for vong in range(1, so_vong + 1):
        model.train()
        toi_uu.zero_grad()
        mat = mat_mat(model(x), y)
        mat.backward()
        toi_uu.step()
        if vong % 10 == 0 or vong == 1:
            with torch.no_grad():
                model.eval()
                s = sai_so_pixel(model(x).numpy(), nhan)
            print(f"{vong:5}{mat.item():12.6f}{np.median(s):22.2f}{s.max():18.2f}", flush=True)
    print(f"Xong trong {time.perf_counter() - t0:.0f} giay")
    s = sai_so_pixel(doan_het(model, anh, "cpu"), nhan)
    dat = np.median(s) < 2.0
    print(f"\n{'DAT' if dat else 'CHUA DAT'}: sai so trung vi {np.median(s):.2f} px "
          f"(can duoi 2 px). Model {'da thuoc' if dat else 'CHUA thuoc'} 20 anh nay.")
    return dat


# ------------------------------------------------------------------ train that
def train_that(noi_tat=True, so_vong=60, lr=1e-3, hat_giong=0):
    """Train tren tap train, moi vong cham diem tren val, GIU LAI BAN TOT NHAT.

    Vi sao giu ban tot nhat tren val chu khong phai ban cuoi cung: cang train lau model
    cang thuoc tap train, den mot luc diem tren val bat dau xau di (overfitting).
    Ban cuoi cung chua chac la ban tot nhat.
    """
    giu_may_thuc()
    thiet_bi = "cuda" if torch.cuda.is_available() else "cpu"
    rng = np.random.default_rng(hat_giong)
    torch.manual_seed(hat_giong)

    anh_tr, nhan_tr = doc_train()
    anh_va, nhan_va = doc_tran(TRAN_VAL)
    model = UNet(noi_tat).to(thiet_bi)
    so_ts = sum(p.numel() for p in model.parameters())
    print(f"Thiet bi {thiet_bi} | noi_tat={noi_tat} | {so_ts:,} trong so")
    print(f"Train {len(anh_tr)} anh ({', '.join(t for t, _ in TRAN_TRAIN)}) | "
          f"Val {len(anh_va)} anh ({TRAN_VAL})")

    toi_uu = torch.optim.Adam(model.parameters(), lr=lr)
    # Giam dan toc do hoc: cuoi buoi can chinh nhe tay de khong pha hong cai da hoc duoc
    lich = torch.optim.lr_scheduler.CosineAnnealingLR(toi_uu, so_vong)
    RA_MODEL.mkdir(exist_ok=True)
    ten_file = RA_MODEL / f"unet{'' if noi_tat else '_khong_noi_tat'}.pt"

    tot_nhat, vong_tot = float("inf"), 0
    print(f"\n{'vong':>5}{'mat mat':>11}{'val trung vi (m)':>18}{'val <0,5m':>11}"
          f"{'giay':>7}  ghi chu")
    for vong in range(1, so_vong + 1):
        t0 = time.perf_counter()
        model.train()
        thu_tu = rng.permutation(len(anh_tr))
        tong_mat = 0.0
        for i in range(0, len(thu_tu), LO):
            lo = thu_tu[i:i + LO]
            cap = [lam_nhieu(anh_tr[k], nhan_tr[k], rng) for k in lo]
            x = dua_vao_model(np.stack([c[0] for c in cap])).to(thiet_bi)
            y = torch.from_numpy(tao_dap_an(np.stack([c[1] for c in cap]))).to(thiet_bi)
            toi_uu.zero_grad()
            mat = mat_mat(model(x), y)
            mat.backward()
            toi_uu.step()
            tong_mat += mat.item() * len(lo)
        lich.step()

        doan = np.array([lay_diem(b)[:2] for b in doan_het(model, anh_va, thiet_bi)], np.float32)
        bd = bang_diem(TRAN_VAL, doan, nhan_va)
        ghi = ""
        if bd["trung_vi_m"] < tot_nhat:
            tot_nhat, vong_tot = bd["trung_vi_m"], vong
            torch.save({"trong_so": model.state_dict(), "noi_tat": noi_tat,
                        "vong": vong, "val_trung_vi_m": tot_nhat}, ten_file)
            ghi = "<- tot nhat, da luu"
        print(f"{vong:5}{tong_mat / len(anh_tr):11.6f}{bd['trung_vi_m']:18.3f}"
              f"{bd['ti_le_duoi_0_5m']:11.1%}{time.perf_counter() - t0:7.0f}  {ghi}", flush=True)

    print(f"\nTot nhat o vong {vong_tot}: val trung vi {tot_nhat:.3f} m. Da luu {ten_file}")
    return tot_nhat


if __name__ == "__main__":
    viec = sys.argv[1] if len(sys.argv) > 1 else ""
    if viec == "thu":
        hoc_thuoc()
    elif viec == "ve":
        ve_kiem_tra()
    elif viec == "that":
        so_vong = int(sys.argv[2]) if len(sys.argv) > 2 else 60
        noi_tat = not (len(sys.argv) > 3 and sys.argv[3] == "khong")
        train_that(noi_tat=noi_tat, so_vong=so_vong)
    else:
        print(__doc__)
