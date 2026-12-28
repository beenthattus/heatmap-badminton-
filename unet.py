"""U-Net tim chan VDV A tren anh da cat (phan cua Tu).

Y tuong: thay vi bat model doan thang ra hai so x, y, ta bat no ve mot
"ban do nhiet" (heatmap) - anh mot kenh, cho nao sang thi chan A o do.
Doan ra mot anh de hon doan ra hai so, vi moi pixel la mot cau hoi rieng
"chan A co o day khong", va model nhin thay loi sai o dung cho nao tren anh.

Tu kiem tra:  python unet.py
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

RONG, CAO = 320, 192          # kich thuoc anh vao, giong buoc4_cat_san.py
RONG_RA, CAO_RA = 160, 96     # ban do nhiet ra, nho hon 2 lan
BUOC = 2                      # anh vao / ban do ra
SIGMA = 2.5                   # be rong dom Gaussian, don vi pixel tren ban do ra
TRONG_SO = 10.0               # phat nang sai o vung dom sang gap bao nhieu lan


# ---------------------------------------------------------------- dap an
def tao_dap_an(nhan, sigma=SIGMA):
    """Nhan (x, y) tren anh da cat -> ban do nhiet co dom Gaussian tai do.

    nhan: (2,) hoac (N, 2). Nhan NaN (anh Null, khong thay A) -> ban do toan 0.
    Tra ve (N, 96, 160) gia tri 0-1, dinh dom bang dung 1.

    Vi sao la dom Gaussian chu khong phai mot pixel sang duy nhat?
    Mot pixel sang giua 15.360 pixel den thi model hau nhu khong bao gio
    tim dung, va doan toan 0 cung gan nhu khong bi phat. Dom mo cho model
    diem thuong khi doan "gan dung", nen no biet huong di de sua dan.
    """
    nhan = np.atleast_2d(np.asarray(nhan, np.float32))
    tam = nhan / BUOC                                   # doi sang toa do ban do ra
    cot = np.arange(RONG_RA, dtype=np.float32)
    hang = np.arange(CAO_RA, dtype=np.float32)
    dx2 = (cot[None, :] - tam[:, 0:1]) ** 2             # (N, 160) khoang cach ngang
    dy2 = (hang[None, :] - tam[:, 1:2]) ** 2            # (N, 96)  khoang cach doc
    with np.errstate(invalid="ignore"):
        bando = np.exp(-(dy2[:, :, None] + dx2[:, None, :]) / (2 * sigma ** 2))
    bando[np.isnan(nhan[:, 0])] = 0                     # anh Null: khong co dom nao
    return bando.astype(np.float32)


def lay_diem(bando, ban_kinh=4):
    """Ban do nhiet (96, 160) -> x, y tren anh da cat, va do tin cay 0-1.

    Hai buoc:
    1. argmax: tim pixel sang nhat. Chi cho vi tri chinh xac toi 1 pixel ban do,
       tuc 2 pixel anh da cat.
    2. Trung binh co trong so quanh dinh: lay cac pixel lan can, coi do sang
       la "so phieu", tinh diem trung binh. Nho vay ket qua min hon muc pixel.
    Do tin cay = do sang cua dinh. Gan 0 = model khong thay A (anh Null, replay).
    Luu y: nhan nam sat mep anh (duoi 5 px) thi dom bi cut mat mot nua, ket qua
    lech toi 3 px. Khong sua duoc, vi thong tin da mat that. Giua anh: 0,25 px.
    """
    bando = np.asarray(bando, np.float32)
    y0, x0 = np.unravel_index(int(bando.argmax()), bando.shape)
    dinh = float(bando[y0, x0])
    y1, y2 = max(0, y0 - ban_kinh), min(bando.shape[0], y0 + ban_kinh + 1)
    x1, x2 = max(0, x0 - ban_kinh), min(bando.shape[1], x0 + ban_kinh + 1)
    o = np.clip(bando[y1:y2, x1:x2], 0, None)           # bo gia tri am cho khoi lech
    tong = float(o.sum())
    if tong <= 0:                                       # ban do toan 0 hoac toan am
        return float(x0 * BUOC), float(y0 * BUOC), dinh
    hang, cot = np.mgrid[y1:y2, x1:x2]
    x = float((o * cot).sum() / tong)
    y = float((o * hang).sum() / tong)
    return x * BUOC, y * BUOC, dinh


def mat_mat(doan, dap_an, trong_so=TRONG_SO):
    """MSE co trong so. doan va dap_an: tensor (N, 96, 160).

    MSE = trung binh binh phuong sai lech tung pixel. Van de: nen chiem
    99,7% so pixel, nen model chi can doan toan 0 la da co MSE rat nho.
    Chua: pixel nao trong dap an cang sang thi sai o do cang bi phat nang.
    """
    w = 1 + trong_so * dap_an
    return (w * (doan - dap_an) ** 2).mean()


# ---------------------------------------------------------------- model
def khoi(vao, ra):
    """Mot "khoi" cua U-Net: hai lop tich chap 3x3 noi tiep.

    Conv2d  = tich chap: truot mot o vuong 3x3 khap anh, moi vi tri nhan mot
              bo so roi cong lai. Day la cach model hoc cac hinh thu nho
              (vach, canh, nguoi) ma khong can biet chung nam o dau.
    BatchNorm = chuan hoa so lieu giua chung cho train on dinh, nhanh hoi tu.
    ReLU    = cat bo phan am (max(0, x)). Khong co no thi nhieu lop conv
              chong len nhau van chi tuong duong mot lop.
    """
    return nn.Sequential(
        nn.Conv2d(vao, ra, 3, padding=1, bias=False), nn.BatchNorm2d(ra), nn.ReLU(inplace=True),
        nn.Conv2d(ra, ra, 3, padding=1, bias=False), nn.BatchNorm2d(ra), nn.ReLU(inplace=True))


class UNet(nn.Module):
    """Chu U: di xuong cho nho lai de nhin rong, roi di len cho to lai.

    Di xuong (max_pool2d chia doi kich thuoc) de mot pixel o tang sau "nhin"
    duoc mot vung rong tren anh goc - can thiet de biet day la nguoi chu khong
    phai vet nhieu. Di len de tra ve ban do du to ma cham diem chan.

    noi_tat = skip connection: noi thang ket qua tang nong sang tang sau.
    Tang nong biet ro vi tri (chua bi thu nho), tang sau biet ro "cai gi".
    Ghep lai thi vua biet la nguoi, vua biet nguoi o dung pixel nao.
    Dat noi_tat=False de lam thi nghiem so sanh (muc 7 trong claude.md).
    """

    def __init__(self, noi_tat=True):
        super().__init__()
        self.noi_tat = noi_tat
        self.e1 = khoi(2, 16)                            # 192 x 320
        self.e2 = khoi(16, 32)                           #  96 x 160
        self.e3 = khoi(32, 64)                           #  48 x  80
        self.e4 = khoi(64, 128)                          #  24 x  40  (day chu U)
        self.len3 = nn.ConvTranspose2d(128, 64, 2, stride=2)
        self.d3 = khoi(64 + 64 if noi_tat else 64, 64)   #  48 x  80
        self.len2 = nn.ConvTranspose2d(64, 32, 2, stride=2)
        self.d2 = khoi(32 + 32 if noi_tat else 32, 32)   #  96 x 160
        self.ra = nn.Conv2d(32, 1, 1)                    # gop 32 kenh thanh 1 ban do

    def forward(self, x):
        """x: (N, 2, 192, 320) -> (N, 96, 160). Khong qua sigmoid: de MSE tu keo."""
        e1 = self.e1(x)
        e2 = self.e2(F.max_pool2d(e1, 2))
        e3 = self.e3(F.max_pool2d(e2, 2))
        e4 = self.e4(F.max_pool2d(e3, 2))
        d3 = self.len3(e4)
        d3 = self.d3(torch.cat([d3, e3], 1) if self.noi_tat else d3)
        d2 = self.len2(d3)
        d2 = self.d2(torch.cat([d2, e2], 1) if self.noi_tat else d2)
        return self.ra(d2)[:, 0]                         # bo chieu kenh thua


def dua_vao_model(anh, chia=255):
    """Anh -> tensor (N, 2, 192, 320) gia tri 0-1, san sang dua vao model.

    PyTorch xep kenh truoc (N, C, H, W), OpenCV xep kenh sau (H, W, C), nen phai doi.

    chia=255: dau vao la so nguyen 0-255, nhu d["anh"] trong file npz. Dung khi train.
    chia=1:   dau vao DA la 0-1 roi, nhu giao dien predict() o claude.md muc 6.
    Chia hai lan thi gia tri chi con 0-0,004: model van chay, khong bao loi gi,
    nhung doan sai hoan toan va do tin cay tut ve gan 0. Da dinh mot lan.
    """
    x = np.asarray(anh, np.float32) / chia
    if x.ndim == 3:
        x = x[None]
    return torch.from_numpy(np.ascontiguousarray(x.transpose(0, 3, 1, 2)))


# ---------------------------------------------------------------- tu kiem tra
if __name__ == "__main__":
    import time

    print("== 1. Dap an va lay diem ==")
    b = tao_dap_an([100.0, 50.0])[0]
    print(f"  ban do ra       {b.shape}, dinh = {b.max():.4f} (phai la 1.0000)")
    print(f"  dinh nam o      (hang {np.unravel_index(b.argmax(), b.shape)[0]}, "
          f"cot {np.unravel_index(b.argmax(), b.shape)[1]}) (phai la hang 25, cot 50)")
    print(f"  lay diem ra     {tuple(round(v, 3) for v in lay_diem(b))} (phai la 100, 50, 1.0)")

    rng = np.random.default_rng(0)
    nhan = rng.uniform([0, 0], [RONG - 1, CAO - 1], size=(500, 2)).astype(np.float32)
    ra = np.array([lay_diem(h)[:2] for h in tao_dap_an(nhan)], np.float32)
    sai = np.linalg.norm(ra - nhan, axis=1)
    print(f"  500 nhan ngau nhien: sai so trung vi {np.median(sai):.3f} px, "
          f"lon nhat {sai.max():.3f} px (anh da cat)")

    null = tao_dap_an([[np.nan, np.nan]])[0]
    print(f"  anh Null:       tong ban do = {null.sum():.1f}, do tin cay = {lay_diem(null)[2]:.1f} "
          f"(phai la 0.0 va 0.0)")

    print("\n== 2. Model ==")
    for noi_tat in (True, False):
        m = UNet(noi_tat)
        n = sum(p.numel() for p in m.parameters())
        with torch.no_grad():
            y = m(torch.zeros(2, 2, CAO, RONG))
        print(f"  noi_tat={str(noi_tat):5} so trong so {n:,}  dau ra {tuple(y.shape)}")

    print("\n== 3. Mat mat ==")
    m = UNet().eval()
    dap_an = torch.from_numpy(tao_dap_an(nhan[:8]))
    print(f"  doan dung het   {mat_mat(dap_an, dap_an):.6f} (phai la 0.000000)")
    print(f"  doan toan 0     {mat_mat(torch.zeros_like(dap_an), dap_an):.6f}")
    print(f"  model chua train{mat_mat(m(dua_vao_model(rng.integers(0, 255, (8, CAO, RONG, 2)))), dap_an):.6f}")

    print("\n== 4. Toc do tren CPU ==")
    x = dua_vao_model(rng.integers(0, 255, (16, CAO, RONG, 2)))
    with torch.no_grad():
        m(x[:1])                                          # chay nong may
        t = time.perf_counter()
        m(x)
        giay = time.perf_counter() - t
    print(f"  {giay / 16 * 1000:.0f} ms moi anh (theo lo 16 anh)")
