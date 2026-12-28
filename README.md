# Heatmap vùng hoạt động của vận động viên cầu lông

Bài cuối kì môn Introduction to AI. Đưa vào video đánh đơn quay từ phía sau sân,
chương trình trả về **heatmap 2D nhìn từ trên xuống** cho thấy vận động viên A
(người ở nửa sân gần camera) hay đứng ở đâu.

Cùng một bài toán, cùng một bộ dữ liệu, nhóm giải bằng **ba model khác nhau** rồi so sánh:
U-Net, CNN, Random Forest.

> 👥 **Người trong nhóm đọc [HUONG_DAN_NHOM.md](HUONG_DAN_NHOM.md) trước:**
> việc của từng người, cách lấy ảnh về máy, và hướng dẫn dùng GitHub Desktop từ đầu.

## Quy trình

```
video → 4 góc sân → trừ nền → cắt nửa sân A (320x192, 2 kênh) → MODEL → điểm chân (x, y)
      → đổi về ảnh gốc → đổi sang mét → lọc quỹ đạo → heatmap 2D
```

Ba model chỉ khác nhau ở ô `MODEL`. Mọi bước còn lại dùng chung, và ảnh lúc làm dữ liệu
phải đi qua đúng hàm tiền xử lý như lúc chạy video thật.

## Cài đặt

Nên dùng **Python 3.12** — đó là bản nhóm chạy thật (3.12.10, Windows 11).

```
pip install -r requirements.txt
```

> ⚠️ **Máy có Anaconda hoặc Miniconda:** nếu đầu dòng lệnh hiện chữ `(base)`, gõ
> `conda deactivate` **trước khi cài và trước mỗi lần chạy**. Nếu không, pip cài vào
> môi trường conda còn chương trình lại chạy bằng Python khác, và báo lỗi
> `ModuleNotFoundError: No module named 'cv2'`.

**Không cần GPU.** Toàn bộ chương trình chạy trên CPU.

## Cách chạy

Từ một video ra heatmap:

```
python chay_video.py duong/dan/toi/video.mp4
```

Chương trình sẽ hỏi chạy bằng model nào:

```
Chon model:
  1. U-Net
  2. CNN
  3. Random Forest
Nhap so roi bam Enter (de trong = 1, U-Net chinh xac nhat):
```

Bấm thẳng Enter là chạy U-Net — model chính xác nhất trong ba (xem bảng ở mục
[Kết quả](#kết-quả)). Muốn bỏ qua câu hỏi thì ghi số vào sau
tên video:

```
python chay_video.py duong/dan/toi/video.mp4 2      # chay CNN, khong hoi
```

Video **không nằm trong repo** vì quá nặng. Dùng video đánh đơn bất kì, quay từ
**phía sau sân** kiểu truyền hình, thấy đủ bốn góc sân.

Kết quả nằm trong `ket_qua/`:

| File | Nội dung |
| :--- | :--- |
| `<tên video>_heatmap.png` | Heatmap cuối cùng, có ghi tỉ lệ khung dùng được |
| `<tên video>_kiem_tra.mp4` | Video kiểm tra: chấm bám chân A, và heatmap vẽ dần |

Lúc chạy có một cửa sổ: trái là trận đấu với chấm bám chân A (**xanh** = dùng,
**đỏ** = model không chắc nên bỏ), phải là heatmap. Bấm `q` để tắt cửa sổ —
chương trình vẫn chạy tiếp và nhanh hơn hẳn.

Ba model thay được cho nhau vì cùng có một hàm `predict(ảnh) -> x, y, độ_tin_cậy`.
Muốn thêm model thứ tư thì chỉ cần thêm một dòng vào ô `MODEL` đầu `chay_video.py`.

Chạy riêng từng bước xử lý ảnh:

```
python xu_ly_anh/buoc2_tim_goc.py    # thêm đường dẫn video nếu muốn chạy với video
python xu_ly_anh/buoc3_tru_nen.py
python xu_ly_anh/buoc4_cat_san.py
```

## Cấu trúc thư mục

| Thư mục / file | Nội dung | Người phụ trách |
| :--- | :--- | :--- |
| `xu_ly_anh/buoc1_doc_nhan.py` | Đọc nhãn Roboflow, chia lại theo trận → `nhan.csv` | Nam Phong, Vũ |
| `xu_ly_anh/buoc2_tim_goc.py` | Tìm 4 góc sân → `goc_san.json` | Nam Phong, Vũ |
| `xu_ly_anh/buoc3_tru_nen.py` | Tạo ảnh sân trống, trừ nền | Nam Phong, Vũ |
| `xu_ly_anh/buoc4_cat_san.py` | Cắt nửa sân gần, đưa về 320×192 | Nam Phong, Vũ |
| `court_detect.py`, `tim_san.py` | Tự nhận diện 4 góc sân | Nam Phong, Vũ |
| `heatmap_bev.py` | Vẽ heatmap nhìn từ trên xuống, đổi pixel sang mét | Vũ, Tùng, Thanh Phong |
| `goc_san.json` | Tọa độ 4 góc sân của từng trận | Nam Phong, Vũ |
| `chay_video.py` | Từ một video ra heatmap: `python chay_video.py video/2.mp4`, kết quả ở `ket_qua/` | Vũ, Tùng, Thanh Phong |
| `unet.py` | Model U-Net: kiến trúc, tạo đáp án Gaussian, lấy điểm từ bản đồ nhiệt | Tú |
| `train.py` | Train U-Net, tự kiểm tra, vẽ ảnh kiểm tra | Tú |
| `predict_unet.py` | Hàm `predict` của U-Net, dùng cho `chay_video.py` | Tú |
| `Train_UNet_Colab.ipynb` | Bản train U-Net trên Google Colab (có GPU) | Tú |
| `cham_diem.py` | Chấm điểm bằng mét, dùng chung cho cả ba model | Tú |
| `so_sanh_3_model.py` | Chạy cả 3 model một lượt trên cùng video, xuất 3 video riêng + 1 video so sánh có bảng số liệu | Tú |
| `random_forest/random_forest.py` | Model Random Forest: in sai số val và test, train, hàm `predict` | Nam Phong, Thanh Phong |
| `random_forest/random_forest_colab.ipynb` | Bản Random Forest chạy độc lập trên Google Colab | Nam Phong, Thanh Phong |
| `model_da_train/` | Các model đã train | Cả nhóm |
| `requirements.txt` | Thư viện cần cài, kèm phiên bản đã chạy thật | Cả nhóm |
| `BAN_GIAO.md` | Bàn giao phần xử lý ảnh: chấm điểm bằng mét, khung sườn ghép chương trình | Cả nhóm |
| `NHAT_KY.md` | Nhật ký: vấn đề gặp phải và quyết định của nhóm | Cả nhóm |
| `du_lieu/` | Ảnh và nhãn (**không đẩy lên GitHub**, xem mục Dữ liệu) | Nam Phong, Vũ |

## Dữ liệu

2.021 ảnh từ 8 trận, gán nhãn trên Roboflow: mỗi ảnh một điểm = chỗ A đứng trên mặt sân.
**Ảnh không nằm trong repo** vì nặng 288 MB. Chỉ có file nhãn `du_lieu/nhan.csv`.

### Cách lấy ảnh về máy

1. Vào https://app.roboflow.com/tran-tuan-tu/hahahaha-yhw60 → tab **Versions** → **version 1**.
2. Bấm **Download Dataset** → chọn định dạng **COCO** → **Download zip to computer**.
3. Giải nén vào `du_lieu/export/giai_nen/` (sẽ có 3 thư mục `train`, `valid`, `test`).
4. Chạy `python xu_ly_anh/buoc1_doc_nhan.py` để tạo lại `du_lieu/nhan.csv`.

Version 1 đã **tắt Resize và tắt Augmentation**, chỉ bật Auto-Orient. Đừng tạo version
mới với Resize bật, vì ảnh sẽ bị bóp về 640×640 và tọa độ nhãn lệch hết.

### ⚠️ Không dùng cách chia train/valid/test của Roboflow

Roboflow tự chia ngẫu nhiên 70/20/10, làm ảnh của cùng một trận nằm ở cả train lẫn test.
Ảnh trong một trận rất giống nhau, nên điểm số sẽ **cao giả**.

`buoc1_doc_nhan.py` **gộp cả ba thư mục rồi chia lại theo trận**, dựa vào tên file.
Luôn dùng cột `tap` trong `nhan.csv`, đừng dùng thư mục mà Roboflow xếp sẵn.

| Tập | Trận | Số ảnh |
| :--- | :--- | ---: |
| Train | tran01 (246), tran02 (221), tran03 (246), tran04 (292), tran05 (491) | 1.496 |
| Val | tran06 | 246 |
| Test | tran07 (118), tran08 (161) | 279 |

61 ảnh là **Null**: cột `x`, `y` để trống. 60 ảnh trong số đó thuộc tran05, 1 ảnh thuộc tran03.
⚠️ Đã xem lại: cả 61 ảnh đều thấy rõ A, nên phải label bù hoặc bỏ ra trước khi train.

Riêng tran05 là ảnh **1920 × 1080**, bảy trận còn lại 1280 × 720. Code phải chịu được cả hai cỡ.

### Các cột trong `du_lieu/nhan.csv`

| Cột | Nghĩa |
| :--- | :--- |
| `tran` | Mã trận, `tran01`…`tran08` |
| `tap` | `train` / `val` / `test`, chia theo trận |
| `duong_dan` | Chỗ file ảnh sau khi giải nén |
| `ten_goc` | Tên ảnh gốc |
| `rong_anh`, `cao_anh` | Kích thước ảnh |
| `x`, `y` | **Tâm khung** = điểm A đứng trên mặt sân. Trống nếu là ảnh Null |
| `so_nhan` | Số nhãn trong ảnh (0 hoặc 1) |

## Kết quả

Chấm trên tập **val = tran06** (246 ảnh), bằng `python cham_test.py val`. Cả ba model
đi qua **cùng một hàm tiền xử lý** và **cùng một thước đo**, nên so được với nhau.

| | Random Forest | CNN | **U-Net** | U-Net không nối tắt |
| :--- | ---: | ---: | ---: | ---: |
| Sai số trung vị | 0,179 m | 0,133 m | **0,085 m** | 0,092 m |
| Tỉ lệ sai < 0,5 m | 88,2 % | 96,3 % | **98,8 %** | 98,4 % |
| Sai nhiều nhất | 2,47 m | **1,20 m** | 2,02 m | 1,92 m |
| Số trọng số | 200 cây / 380.560 nút | 1.599.938 | **473.569** | 427.489 |
| Dung lượng file | 7,3 MB | 6,4 MB | **1,9 MB** | 1,7 MB |
| Thời gian mỗi ảnh (CPU) | **4 ms** | 46 ms | 38 ms | 32 ms |

U-Net chính xác hơn Random Forest 2,1 lần và nhẹ hơn cả ba. Random Forest chạy nhanh
nhất, gấp 10 lần hai model kia. Thí nghiệm bỏ đường nối tắt (skip connection) của U-Net
làm sai số trên val tăng từ 0,085 lên 0,092 m, quá nhỏ để kết luận. Trên tập test khoảng cách rõ
hơn: tỉ lệ sai < 0,5 m là 89,1 % so với 84,8 %.

Bảng điểm kèm mã băm của từng file model: [`ket_qua/diem_val.md`](ket_qua/diem_val.md).

> Random Forest chấm ở đây là bản **chỉ học tran01–05**. Bản `random_forest.joblib` đem
> nộp đã học cả 8 trận nên không chấm được — nó đã nhìn thấy cả tran06, tran07 và tran08.

### Trên tập test (tran07 và tran08, 276 ảnh)

Tập test được mở **một lần**, tối 28/12/2026, sau khi cả ba nhóm đã chốt model.

| | Random Forest | CNN | **U-Net** | U-Net không nối tắt |
| :--- | ---: | ---: | ---: | ---: |
| Sai số trung vị | 0,223 m | 0,229 m | **0,101 m** | 0,105 m |
| Tỉ lệ sai < 0,5 m | 76,8 % | 76,4 % | **89,1 %** | 84,8 % |
| Sai nhiều nhất | 3,72 m | 4,19 m | **3,02 m** | 5,32 m |

Điểm từng trận và mã băm: [`ket_qua/diem_test.md`](ket_qua/diem_test.md).

## Phân công

| Việc | Người làm |
| :--- | :--- |
| Quản lý dự án, model U-Net | Tú |
| Xử lý ảnh: 4 góc sân, trừ nền, cắt nửa sân | Nam Phong, Vũ |
| Model CNN | Tùng, Vũ |
| Model Random Forest | Nam Phong, Thanh Phong |
| Chấm điểm, lọc quỹ đạo, heatmap, ghép chương trình, video | Vũ, Tùng, Thanh Phong |

Chi tiết và hạn từng việc: `Phan_cong_nhom_Heatmap_cau_long_v3.pdf`.

## Ràng buộc của đề bài

- Không dùng YOLO, thư viện pose có sẵn, hay pre-trained weights. Train từ đầu.
- Roboflow chỉ dùng để gán nhãn, không train và không dùng Auto Label.
- Bản nộp phải chạy được trên máy không có GPU.
