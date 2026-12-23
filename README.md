# Heatmap vùng hoạt động của vận động viên cầu lông

Bài cuối kì môn Introduction to AI. Đưa vào video đánh đơn quay từ phía sau sân,
chương trình trả về **heatmap 2D nhìn từ trên xuống** cho thấy vận động viên A
(người ở nửa sân gần camera) hay đứng ở đâu.

Cùng một bài toán, cùng một bộ dữ liệu, nhóm giải bằng **ba model khác nhau** rồi so sánh:
U-Net, CNN, Random Forest.

## Quy trình

```
video → 4 góc sân → trừ nền → cắt nửa sân A (320x192, 2 kênh) → MODEL → điểm chân (x, y)
      → đổi về ảnh gốc → đổi sang mét → lọc quỹ đạo → heatmap 2D
```

Ba model chỉ khác nhau ở ô `MODEL`. Mọi bước còn lại dùng chung, và ảnh lúc làm dữ liệu
phải đi qua đúng hàm tiền xử lý như lúc chạy video thật.

## Cách chạy

> Chưa viết xong. Sẽ cập nhật khi ghép chương trình (hạn 28/12).

Yêu cầu: Python 3, `numpy`, `opencv-python`, `torch` (bản CPU là đủ, **không cần GPU**).

## Cấu trúc thư mục

| Thư mục / file | Nội dung | Người phụ trách |
| :--- | :--- | :--- |
| `court_detect.py`, `tim_san.py` | Tự nhận diện 4 góc sân | Nam Phong, Vũ |
| `heatmap_bev.py` | Vẽ heatmap nhìn từ trên xuống, đổi pixel sang mét | Vũ, Tùng, Thanh Phong |
| `NHAT_KY.md` | Nhật ký: vấn đề gặp phải và quyết định của nhóm | Cả nhóm |
| `du_lieu/` | Ảnh và nhãn (**không đẩy lên GitHub**, xem mục Dữ liệu) | Nam Phong, Vũ |

## Dữ liệu

2.031 ảnh từ 8 trận, gán nhãn trên Roboflow (một điểm = chỗ A đứng trên mặt sân).
Ảnh không nằm trong repo vì quá nặng.

| Tập | Trận | Số ảnh | Dùng để |
| :--- | :--- | :---: | :--- |
| Train | tran01–tran05 | ~1.260 | Dạy model (tran05 lấy cách một ảnh) |
| Val | tran06 | 246 | Chọn cấu hình tốt nhất |
| Test | tran07, tran08 | 281 | Lấy số cho báo cáo, chỉ mở một lần |

Chia **theo trận**, không trộn ngẫu nhiên: ảnh trong cùng một trận rất giống nhau,
nếu nằm ở cả train và test thì điểm số sẽ cao giả.

## Kết quả

> Chưa chạy. Bảng so sánh ba model sẽ điền sau ngày 27/12.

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
