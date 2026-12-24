# Bàn giao phần xử lý ảnh

Dành cho bạn làm model (U-Net, CNN, Random Forest) và bạn ghép chương trình.
Cập nhật 24/12/2026. Chưa có dữ liệu trên máy thì làm theo Phần 1 của
[HUONG_DAN_NHOM.md](HUONG_DAN_NHOM.md) trước, rồi quay lại đây.

## 1. Đang ở đâu

```
ảnh/video → 4 góc sân → trừ nền → cắt nửa sân gần → MODEL → đổi sang mét → lọc quỹ đạo → heatmap
            └────────────── đã xong ────────────┘   chưa có   có hàm       chưa có        có hàm vẽ
```

Model nhận một ảnh đã cắt và trả về vị trí chân của VĐV A (người ở nửa sân gần camera).
Cả ba nhóm viết cùng một hàm, để phần sau ghép model nào vào cũng chạy:

```python
def predict(anh):
    # anh: (192, 320, 2), giá trị 0-1. Kênh 0 = ảnh xám, kênh 1 = ảnh hiệu
    return x, y, do_tin_cay   # pixel trên ảnh đã cắt; do_tin_cay từ 0 đến 1
```

## 2. Nếu bạn làm model

Cách đọc dữ liệu và chia tập nằm trong `HUONG_DAN_NHOM.md`. Số ảnh có nhãn dùng được:

| Tập | Trận | Số ảnh |
| :--- | :--- | ---: |
| Train | tran01 (246), tran02 (208), tran03 (245), tran04 (292), tran05 (431, lấy cách một ảnh còn 216) | 1.207 |
| Val | tran06 | 246 |
| Test | tran07, tran08. **Chỉ mở khi cả ba nhóm đã chốt model** | 276 |

**Chấm điểm bằng mét, không bằng pixel**, vì một pixel ở gần lưới ứng với quãng đường dài hơn
một pixel ở cuối sân. Lưu đoạn này thành file `.py` ở thư mục gốc của dự án rồi chạy:

```python
import sys
sys.path += ["xu_ly_anh", "."]
import numpy as np
from buoc4_cat_san import cat_sang_goc, chuan_bi
from tim_san import project

def cat_sang_met(ten, diem):
    """diem: (số ảnh, 2) pixel trên ảnh đã cắt -> (số ảnh, 2) mét trên sân."""
    H, _, khung_cat = chuan_bi(ten)
    x, y = cat_sang_goc(diem[:, 0], diem[:, 1], khung_cat)
    return project(np.linalg.inv(H), np.stack([x, y], axis=1))

d = np.load("du_lieu/cat/tran06.npz")
ok = d["dung"] & ~np.isnan(d["nhan"][:, 0])
nhan = d["nhan"][ok]
doan = nhan + [3, 0]      # THAY bằng kết quả model. Ở đây giả vờ đoán lệch 3 pixel sang phải

sai_so = np.linalg.norm(cat_sang_met("tran06", doan) - cat_sang_met("tran06", nhan), axis=1)
print("Sai số trung vị (m):", np.median(sai_so).round(3))
print("Tỉ lệ sai < 0,5 m:", (sai_so < 0.5).mean())
```

Để nguyên mà chạy thì phải ra `0.066` và `1.0`.

## 3. Nếu bạn ghép chương trình

Chạy `buoc2_tim_goc.py` và `buoc3_tru_nen.py` với video trước. Sau đó, đây là khung sườn từ
video ra heatmap. Hàm `predict` ở đây là **giả**, luôn trả về giữa ảnh, để thử đường ống:

```python
import sys
sys.path += ["xu_ly_anh", "."]
from pathlib import Path
import cv2
from buoc2_tim_goc import KHOP_SAN, duyet_video
from buoc4_cat_san import cat_sang_goc, chuan_bi, tien_xu_ly
from heatmap_bev import draw_heatmap, image_to_court
from tim_san import frame_score

def predict(anh):
    return 160, 96, 1.0

video = Path("video/2.mp4")
H, nen, khung_cat = chuan_bi(video.stem)
diem = []                                     # (giây, x mét, y mét)
for i, khung in enumerate(duyet_video(video)):          # 5 khung mỗi giây
    if frame_score(khung, H) < KHOP_SAN:      # cận cảnh, replay: bỏ
        continue
    x, y, tin_cay = predict(tien_xu_ly(khung, nen, khung_cat))
    if tin_cay > 0.5:
        x_met, y_met = image_to_court(H, [cat_sang_goc(x, y, khung_cat)])[0]
        diem.append((i / 5, x_met, y_met))
print(len(diem), "điểm")
cv2.imwrite("heatmap_thu.png", draw_heatmap([(x, y) for _, x, y in diem]))
```

- Tọa độ mét: x từ 0 (trái) đến 6,10 (phải); y từ 6,70 (lưới) đến 13,40 (vạch cuối gần).
- Khi lọc quỹ đạo, **không nối hai điểm cách nhau quá 0,3 giây** (bình thường cách 0,2 giây): ở giữa là chỗ đã bỏ cận cảnh.
- Ngưỡng 0,5 của độ tin cậy là số tạm, cần chọn lại trên val khi có model thật.

## 4. Những điều dễ vướng

- **A mất đầu trong ảnh đã cắt là cố ý.** Khung cắt bắt đầu từ lưới để bỏ VĐV bên kia. Model chỉ cần tìm chân.
- **A ra ngoài khung cắt thì không tìm được.** Trong dữ liệu có 6 nhãn như vậy, đều ở tran02, đã loại.
- **Ảnh hiệu còn sáng ở bóng dưới chân, chữ watermark và logo**, không chỉ ở người.
- **A đang nhảy:** nhãn nằm trên mặt sân bên dưới, không nằm ở giày.
- **Luôn dùng hàm `tien_xu_ly`** cho cả train lẫn chạy thật. Hai bên khác nhau thì model đoán sai mà không báo lỗi.

## 5. Chưa xong, chưa chắc

| Việc | Tình trạng |
| :--- | :--- |
| Duyệt ảnh của 8 trận | Chờ Nam Phong, Vũ. Xem kỹ tran08, trận từng bị nhận nhầm khán đài thành sân |
| 61 ảnh Null | A vẫn hiện rõ mà không có nhãn. Đang bỏ ra; Tú quyết định label bù hay không |
| Video dài trên 10 phút | Chưa thử. Mới chạy một clip 60 giây |
| Video tự quay, camera cố định | Chưa thử. Thầy có thể chấm bằng loại này |

Lý do của từng lựa chọn, kể cả những lần làm sai, nằm trong [NHAT_KY.md](NHAT_KY.md), mục 24/12.
