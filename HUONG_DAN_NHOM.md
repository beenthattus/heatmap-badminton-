# Bàn giao và hướng dẫn dùng GitHub Desktop

Dành cho cả nhóm. Phần 1 là việc của từng người. Phần 2 là hướng dẫn cài và dùng
GitHub Desktop cho người **chưa dùng Git bao giờ** — làm theo đúng thứ tự là được.

---

# Phần 1 — Bàn giao

## Đã xong

| Việc | Kết quả |
| :--- | :--- |
| Gán nhãn | 2.021 ảnh, 1.960 nhãn, class `point`. Lô NPhong2 đã label xong |
| Roboflow version 1 | Đã tạo, **tắt Resize, tắt Augmentation**. Cả nhóm tải được |
| Chia tập theo trận | `du_lieu/nhan.csv` — đã có sẵn trong repo |
| Repo GitHub | Đã lập, cả 5 người có quyền đẩy code |
| Tìm 4 góc sân | Đủ 8 trận, lưu trong `goc_san.json`. **Chờ Nam Phong, Vũ duyệt** |
| Trừ nền, cắt nửa sân gần về 320×192 | Có code, 2.005/2.021 ảnh dùng được. **Chờ Nam Phong, Vũ duyệt** |

## Lấy ảnh về máy

Ảnh **không nằm trong repo** vì nặng 280 MB, clone sẽ rất lâu. Mỗi người tự tải:

1. Vào https://app.roboflow.com/tran-tuan-tu/hahahaha-yhw60 → tab **Versions** → **version 1**.
2. **Download Dataset** → định dạng **COCO** → **Download zip to computer**.
3. Giải nén vào `du_lieu/export/giai_nen/`. Giải nén đúng thì có 3 thư mục `train`, `valid`, `test`.
4. Chạy `python xu_ly_anh/buoc1_doc_nhan.py`. Nó in ra bảng số ảnh từng trận và tạo lại `du_lieu/nhan.csv`.

Nếu bảng in ra giống bảng dưới đây là đúng.

## Tạo dữ liệu cho model (cả ba nhóm dùng chung)

Có ảnh rồi thì mở Terminal ở thư mục dự án, chạy lần lượt:

```powershell
pip install numpy opencv-python
python xu_ly_anh/buoc2_tim_goc.py
python xu_ly_anh/buoc3_tru_nen.py
python xu_ly_anh/buoc4_cat_san.py
```

Mỗi lệnh chạy dưới một phút trên máy Tú. Xong thì xem ảnh trong `du_lieu/kiem_tra/`:

| Ảnh | Đúng khi |
| :--- | :--- |
| `goc_tran01.jpg` | 4 vòng vàng ở 4 góc sân, vạch đỏ trùng vạch trắng |
| `tru_nen_tran01.jpg` | Cột giữa không còn người, cột phải người sáng và sân tối |
| `cat_tran01.jpg` | Chấm đỏ ở chân A. A mất đầu là bình thường, model chỉ cần tìm chân |

Muốn thử với video thì thêm đường dẫn vào cả ba lệnh, ví dụ `python xu_ly_anh/buoc2_tim_goc.py video/2.mp4`.

**Đọc dữ liệu để train:** mỗi trận một file `du_lieu/cat/tranXX.npz`.

```python
import numpy as np
d = np.load("du_lieu/cat/tran01.npz")
ok = d["dung"] & ~np.isnan(d["nhan"][:, 0])   # bỏ ảnh sai góc quay và ảnh Null
anh = d["anh"][ok] / 255     # (số ảnh, 192, 320, 2): kênh 0 = ảnh xám, kênh 1 = ảnh hiệu
nhan = d["nhan"][ok]         # (số ảnh, 2): x, y của chân A trên ảnh 320×192
```

- Train: tran01–05, riêng **tran05 lấy cách một ảnh** (`anh[::2]` **và** `nhan[::2]`). Val: tran06.
- **Không đụng tới tran07, tran08** (test) cho đến khi cả ba nhóm chốt model.
- Lúc chạy thật cũng phải dùng hàm `tien_xu_ly` trong `buoc4_cat_san.py`, đừng tự viết hàm khác.

## Lưu ý về version Roboflow

**Đừng tạo version mới với Resize bật.** Ảnh sẽ bị bóp về 640×640 và toàn bộ tọa độ nhãn lệch.

## ⚠️ Đừng dùng cách chia train/valid/test của Roboflow

Roboflow tự chia ngẫu nhiên 70/20/10, nên ảnh của **cùng một trận nằm ở cả train lẫn test**.
Đã kiểm chứng: ảnh trận Kento Momota (đáng lẽ là test) đang nằm ở cả `train` lẫn `valid`.

Ảnh trong một trận rất giống nhau. Nếu trận đó vừa dạy model vừa dùng để chấm điểm thì
**điểm số cao giả**, báo cáo sẽ sai và thầy sẽ hỏi ngay.

`buoc1_doc_nhan.py` đã gộp cả 3 thư mục rồi **chia lại theo trận**. Luôn dùng **cột `tap`**
trong `nhan.csv`, đừng dùng thư mục mà Roboflow xếp sẵn.

| Tập | Trận | Số ảnh |
| :--- | :--- | ---: |
| train | tran01 (246), tran02 (221), tran03 (246), tran04 (292), tran05 (491) | 1.496 |
| val | tran06 (246) | 246 |
| test | tran07 (118), tran08 (161) | 279 |

## Những điều cần biết về dữ liệu

- **Cột `x`, `y` đã là tâm khung** = điểm A đứng trên mặt sân. Không phải tự tính `(xmin+xmax)/2` nữa.
- **⚠️ 61 ảnh Null** (cột `x`, `y` để trống; 60 ảnh ở tran05, 1 ảnh ở tran03): đã xem lại thì
  **cả 61 ảnh đều thấy rõ A**, không phải cận cảnh hay replay. Đừng dạy model rằng đó là ảnh
  "không có A". Trong lúc chờ quyết định label bù, bỏ chúng ra như đoạn code trên.
- **16 ảnh bị loại** (`dung` = False): 10 ảnh quay từ góc khác (7 ở tran02, 3 ở tran07) và
  6 ảnh tran02 có nhãn nằm ngoài vùng cắt.
- **tran05 là ảnh 1920 × 1080**, bảy trận còn lại 1280 × 720. Code phải chịu được cả hai cỡ.
- 10 ảnh không vào Dataset (0,5%), là mấy ảnh còn sót chưa label. Bỏ qua.

## Việc còn lại

| Người | Việc | Xong khi | Hạn |
| :--- | :--- | :--- | :--- |
| Nam Phong, Vũ | Duyệt góc sân, trừ nền, ảnh đã cắt của cả 8 trận | Đã xem đủ ảnh trong `du_lieu/kiem_tra/`, đúng như bảng ở trên | 24/12 |
| Tú | Model U-Net | Có bảng điểm trên val | 26/12 |
| Tùng, Vũ | Model CNN | Có bảng điểm trên val | 26/12 |
| Nam Phong, Thanh Phong | Model Random Forest | Có bảng điểm trên val | 26/12 |
| Vũ, Tùng, Thanh Phong | Chấm điểm, lọc quỹ đạo, heatmap, ghép chương trình, video | Chạy một lệnh ra heatmap, không cần GPU | 27–28/12 |
| Tú | Gộp báo cáo, nộp bài | Đủ báo cáo, GitHub, video | 29/12 |

**Lưu ý cho Nam Phong và Vũ:** `tim_san.py` đã chạy trên ảnh thật của 8 trận. tran08 từng bị nhận
nhầm khán đài thành sân, đã sửa, nên xem kỹ trận này. Quá trình làm và lý do nằm trong
`NHAT_KY.md`, mục 24/12. Với video, mới thử một clip 60 giây, chưa thử trận dài trên 10 phút.

---

# Phần 2 — Dùng GitHub Desktop

Git là công cụ lưu lại lịch sử thay đổi của cả nhóm: ai sửa gì, lúc nào, và gộp bài 5 người
lại một chỗ. GitHub Desktop là bản có giao diện bấm chuột, khỏi gõ lệnh.

Ba từ phải hiểu, chỉ ba từ thôi:

| Từ | Nghĩa |
| :--- | :--- |
| **Clone** | Tải repo từ mạng về máy mình. Chỉ làm **một lần duy nhất** |
| **Commit** | "Chụp ảnh" các file vừa sửa, kèm một câu ghi chú. Mới chỉ lưu **ở máy mình** |
| **Push** | Đẩy các commit lên GitHub để 4 người kia thấy được |

Commit mà quên Push thì **không ai thấy bài của bạn**. Đây là lỗi hay gặp nhất.

## Bước 1 — Cài và đăng nhập

1. Tải ở https://desktop.github.com → cài như phần mềm thường.
2. Mở lên → **Sign in to GitHub.com** → trình duyệt hiện ra → đăng nhập tài khoản GitHub của bạn.
3. Nó hỏi tên và email để ghi vào commit → cứ để mặc định → **Finish**.

**Kiểm tra:** góc trên bên trái hiện tên tài khoản của bạn.

## Bước 2 — Clone repo về máy (chỉ làm một lần)

1. Menu **File** → **Clone repository…**
2. Chọn tab **GitHub.com**. Trong danh sách sẽ thấy `beenthattus/heatmap-badminton-`.
   - Không thấy? Nghĩa là bạn chưa bấm nhận lời mời. Mở email GitHub, bấm **Accept invitation**, rồi bấm nút làm mới trong GitHub Desktop.
3. Ô **Local path**: chọn chỗ để thư mục dự án, ví dụ `D:\Heatmap_Badminton`.
   **Đừng để trong OneDrive hay Google Drive** — hai thứ đó đồng bộ ngầm và làm hỏng Git.
4. Bấm **Clone**.

**Kiểm tra:** mở thư mục vừa chọn, thấy `README.md`, `court_detect.py`, `xu_ly_anh/`.

## Bước 3 — Mỗi lần ngồi vào làm: bấm Pull trước

Ở thanh trên cùng có nút **Fetch origin**. Bấm nó.

- Nếu nó đổi thành **Pull origin** kèm một con số → bấm tiếp để lấy bài mới của các bạn về.
- Nếu không đổi gì → bạn đang có bản mới nhất, làm tiếp được.

**Làm bước này trước khi sửa bất cứ thứ gì.** Bỏ qua nó là nguồn gốc của mọi xung đột.

## Bước 4 — Làm bài

Mở thư mục dự án, viết code như bình thường bằng VS Code hay editor quen dùng.

**Mỗi người làm trong thư mục riêng của mình** để không giẫm chân nhau:

| Thư mục | Người |
| :--- | :--- |
| `xu_ly_anh/` | Nam Phong, Vũ |
| `unet/` | Tú |
| `cnn/` | Tùng, Vũ |
| `random_forest/` | Nam Phong, Thanh Phong |
| `chung/` | Vũ, Tùng, Thanh Phong (chấm điểm, heatmap, ghép chương trình) |

Chưa có thư mục của mình thì cứ tạo mới.

## Bước 5 — Commit

Quay lại GitHub Desktop. Cột trái, tab **Changes**, liệt kê các file bạn vừa sửa.

1. Nhìn qua danh sách xem có đúng là file mình vừa sửa không.
2. Ô **Summary** ở góc dưới bên trái: gõ một câu ngắn nói bạn vừa làm gì.
   Ví dụ: `Them ham tru nen bang trung vi`. Viết không dấu cho an toàn.
3. Bấm nút xanh **Commit to main**.

## Bước 6 — Push

Bấm **Push origin** ở thanh trên cùng. Xong. Giờ cả nhóm thấy được bài của bạn.

**Kiểm tra:** vào https://github.com/beenthattus/heatmap-badminton- bằng trình duyệt,
thấy câu ghi chú của mình ở đầu danh sách file.

## Gặp lỗi thì làm gì

| Hiện tượng | Nguyên nhân | Cách xử lý |
| :--- | :--- | :--- |
| Danh sách Changes có **hàng nghìn file** | Bạn lỡ kéo ảnh dữ liệu vào repo | **Dừng lại, đừng commit.** Nhắn Tú |
| Nút Push báo **"Pull before push"** | Bạn kia vừa đẩy bài lên trước | Bấm **Pull origin**, rồi Push lại |
| Hiện chữ **"conflict"** | Hai người sửa cùng một file, cùng một chỗ | Đừng tự sửa. Chụp màn hình gửi Tú |
| Commit rồi mà bạn khác không thấy | Quên Push | Bấm **Push origin** |
| Muốn bỏ hết những gì vừa sửa | | Chuột phải lên file trong tab Changes → **Discard changes** |

## Ba quy tắc, nhớ đúng ba cái này

1. **Pull trước khi làm, Push sau khi làm.** Không có ngoại lệ.
2. **Không đẩy ảnh, video, file zip lên repo.** File `.gitignore` đã chặn sẵn, đừng tìm cách ép.
3. **Kẹt quá 2 tiếng thì nhắn Tú**, đừng ngồi mò một mình. Nhóm chỉ còn vài ngày.
