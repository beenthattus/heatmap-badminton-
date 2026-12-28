import glob, os, copy
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from google.colab import drive

drive.mount('/content/drive')

# ================= CẤU HÌNH TỐI ƯU =================
THU_MUC = "/content/drive/MyDrive/foot/processed/"
LUU = os.path.join(THU_MUC, "cnn_1207.pt")           # tên mới, không ghi đè model cũ
H, W = 192, 320
EPOCHS, BATCH, LR, WD = 120, 32, 1e-3, 1e-3  # Tăng WD lên 1e-3 để chống overfitting mạnh hơn
PATIENCE = 25
EMA_DECAY = 0.998
DICH_MAX = 12                                # Tăng mạnh dịch ảnh ngẫu nhiên từ 6 lên 12
VAL_TRAN, TEST_TRAN = {"tran06"}, {"tran07", "tran08"}
SEED = 0

torch.manual_seed(SEED); np.random.seed(SEED)
DEV = "cuda" if torch.cuda.is_available() else "cpu"
torch.backends.cudnn.benchmark = True
SC = torch.tensor([W, H], dtype=torch.float32)

# ================= NẠP DỮ LIỆU =================
def nap(f):
    z = np.load(f)
    giu = z["dung"] & np.isfinite(z["nhan"]).all(axis=1)   # bỏ sai góc và Null
    anh = z["anh"][giu]
    nhan = z["nhan"][giu].astype(np.float32)
    if os.path.basename(f) == "tran05.npz":      # lấy cách một ảnh, giống U-Net và Random Forest
        anh, nhan = anh[::2], nhan[::2]
    return (torch.from_numpy(np.ascontiguousarray(anh.transpose(0, 3, 1, 2))),
            torch.from_numpy(nhan))

parts = {"train": [], "val": [], "test": []}
for f in sorted(glob.glob(os.path.join(THU_MUC, "tran*.npz"))):
    ten = os.path.basename(f)[:-4]
    tap = "val" if ten in VAL_TRAN else "test" if ten in TEST_TRAN else "train"
    parts[tap].append(nap(f))
for tap, ds in parts.items():
    assert ds, f"Tập {tap} rỗng, kiểm tra VAL_TRAN và TEST_TRAN."

def gop(ds):
    return torch.cat([d[0] for d in ds]), torch.cat([d[1] for d in ds])

Xtr, Ytr = gop(parts["train"])
Xva, Yva = gop(parts["val"])
Xte, Yte = gop(parts["test"])
print(f"train {len(Xtr)} | val {len(Xva)}")
assert (len(Xtr), len(Xva)) == (1207, 246), "Số ảnh khác quy định của nhóm, kiểm tra file .npz"

# ================= MÔ HÌNH: CNN + CoordConv =================
def khoi(i, o):
    return nn.Sequential(nn.Conv2d(i, o, 3, padding=1, bias=False), nn.BatchNorm2d(o),
                         nn.ReLU(inplace=True), nn.MaxPool2d(2))

def them_toa_do(x):
    """Thêm 2 kênh tọa độ (x, y) để CNN biết vị trí tuyệt đối trong ảnh."""
    B = x.shape[0]
    xx = torch.linspace(-1, 1, W, device=x.device).view(1, 1, 1, W).expand(B, 1, H, W)
    yy = torch.linspace(-1, 1, H, device=x.device).view(1, 1, H, 1).expand(B, 1, H, W)
    return torch.cat([x, xx, yy], 1)

class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Sequential(khoi(4, 32), khoi(32, 64), khoi(64, 96),
                                  khoi(96, 128), khoi(128, 160))
        self.fc = nn.Sequential(nn.Flatten(), nn.Linear(160 * 6 * 10, 128), nn.ReLU(inplace=True),
                                nn.Dropout(0.4), nn.Linear(128, 2))  # Tăng Dropout từ 0.3 lên 0.4

    def forward(self, x):
        return torch.sigmoid(self.fc(self.conv(them_toa_do(x))))   # tọa độ chuẩn hóa 0..1

# ================= TĂNG CƯỜNG DỮ LIỆU =================
def dich_anh(img, dx, dy):
    """Dịch bằng đệm 0, không làm pixel vòng sang phía đối diện."""
    out = torch.zeros_like(img)
    sy0, sy1 = max(0, -dy), H - max(0, dy)
    dy0, dy1 = max(0, dy), H - max(0, -dy)
    sx0, sx1 = max(0, -dx), W - max(0, dx)
    dx0, dx1 = max(0, dx), W - max(0, -dx)
    out[:, dy0:dy1, dx0:dx1] = img[:, sy0:sy1, sx0:sx1]
    return out

def tang_cuong(x, y):
    """x (B,2,H,W) in [0,1], y (B,2) pixel."""
    B = x.shape[0]
    x, y = x.clone(), y.clone()
    lat = torch.rand(B, device=DEV) < 0.5                 # lật ngang, nhãn x -> W-1-x
    x = torch.where(lat[:, None, None, None], x.flip(-1), x)
    y[:, 0] = torch.where(lat, (W - 1) - y[:, 0], y[:, 0])
    a = 0.8 + 0.4 * torch.rand(B, 1, 1, device=DEV)       # sáng/tương phản
    b = 0.1 * (torch.rand(B, 1, 1, device=DEV) - 0.5)
    x[:, 0] = (x[:, 0] * a + b).clamp(0, 1)
    x = (x + 0.02 * torch.randn_like(x)).clamp(0, 1)      # nhiễu nhẹ
    for i in range(B):
        dx, dy = np.random.randint(-DICH_MAX, DICH_MAX + 1, 2)
        if dx == 0 and dy == 0:
            continue
        nx, ny = y[i, 0].item() + dx, y[i, 1].item() + dy
        if not (0 <= nx < W and 0 <= ny < H):
            continue
        y[i, 0], y[i, 1] = nx, ny
        x[i] = dich_anh(x[i], int(dx), int(dy))
    return x, y

# ================= ĐÁNH GIÁ =================
@torch.no_grad()
def du_doan(net, X):
    """Dự đoán pixel, có TTA lật ngang (trung bình gốc và ảnh lật)."""
    net.eval()
    out = []
    for i in range(0, len(X), 128):
        x = X[i:i + 128].to(DEV).float() / 255
        p = net(x) * SC.to(DEV)
        pf = net(x.flip(-1)) * SC.to(DEV)
        pf[:, 0] = (W - 1) - pf[:, 0]
        out.append(((p + pf) / 2).cpu())
    return torch.cat(out)

def sai_so(net, X, Y):
    p = du_doan(net, X)
    return (p - Y).norm(dim=1).mean().item()

# ================= HUẤN LUYỆN =================
model = CNN().to(DEV)
ema = copy.deepcopy(model).eval()
opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WD)
sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS)

@torch.no_grad()
def cap_nhat_ema():
    for pe, pm in zip(ema.parameters(), model.parameters()):
        pe.mul_(EMA_DECAY).add_(pm.detach(), alpha=1 - EMA_DECAY)
    for be, bm in zip(ema.buffers(), model.buffers()):
        be.copy_(bm)

best, best_loss, cho = float("inf"), float("nan"), 0
for ep in range(1, EPOCHS + 1):
    model.train()
    tong, n = 0.0, 0
    for idx in torch.randperm(len(Xtr)).split(BATCH):
        if len(idx) < 2:
            continue
        x = Xtr[idx].to(DEV).float() / 255
        y = Ytr[idx].to(DEV)
        x, y = tang_cuong(x, y)
        t = y / SC.to(DEV)
        loss = F.smooth_l1_loss(model(x), t, beta=0.02)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        opt.step()
        cap_nhat_ema()
        tong += loss.item() * len(idx); n += len(idx)
    sch.step()
    loss_ep = tong / n

    sv = sai_so(ema, Xva, Yva)
    
    # In tiến trình từng epoch
    print(f"Epoch {ep:03d}/{EPOCHS:03d} | Train Loss: {loss_ep:.6f} | Val Error: {sv:.1f} px")
    
    if sv < best:
        best, best_loss, cho = sv, loss_ep, 0
        torch.save(ema.state_dict(), LUU)
    else:
        cho += 1
        if cho >= PATIENCE:
            print("Dừng sớm (Early stopping).")
            break

# ================= KẾT QUẢ CUỐI =================
ema.load_state_dict(torch.load(LUU, map_location=DEV))
print("\n--- Kết quả tốt nhất ---")
print(f"Loss: {best_loss:.4f}")
print(f"Sai số VAL sau train: {sai_so(ema, Xva, Yva):.1f} px")
# Test: chỉ để BÁO CÁO, không dùng để chọn hay chỉnh model
for ten, (X, Y) in zip(sorted(TEST_TRAN), parts["test"]):
    print(f"Sai số TEST {ten}: {sai_so(ema, X, Y):.1f} px ({len(X)} ảnh)")
print(f"Sai số TEST gộp: {sai_so(ema, Xte, Yte):.1f} px ({len(Xte)} ảnh)")
