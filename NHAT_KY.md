# Nhật ký nhóm

Mỗi người ghi mỗi ngày. Mẫu: **Vấn đề → Các lựa chọn → Chọn gì, vì sao → Kết quả →
Sai ở đâu, sửa thế nào → Bài học**.

---

## 23/12 — Tú — Lập repo GitHub cho nhóm

- **Vấn đề:** 5 người cùng sửa code, cần nơi chung để gộp bài và để nộp cho thầy.
- **Các lựa chọn:** gửi file qua Zalo / Google Drive dùng chung / repo GitHub.
- **Chọn gì, vì sao:** repo GitHub, vì đề bài bắt buộc nộp GitHub, và chỉ GitHub mới
  giữ được lịch sử ai sửa gì lúc nào.
- **Kết quả:** đã tạo repo. (Điền link sau khi push xong.)
- **Sai ở đâu, sửa thế nào:** đang làm.
- **Bài học:** điền sau.

## 23/12 — Tú — Ảnh dữ liệu có nên đẩy lên GitHub không?

- **Vấn đề:** 2.031 ảnh, khoảng vài trăm MB.
- **Các lựa chọn:** đẩy hết lên repo / dùng Git LFS / để ngoài repo và ghi link tải.
- **Chọn gì, vì sao:** để ngoài repo (`du_lieu/` nằm trong `.gitignore`), vì GitHub giới hạn
  100 MB mỗi file và khuyên repo dưới 1 GB; repo nặng thì các bạn clone rất lâu.
  Model đã train chỉ khoảng vài MB nên vẫn đẩy lên bình thường.
- **Kết quả:** điền sau khi cả nhóm clone thử.
- **Sai ở đâu, sửa thế nào:** điền trong lúc làm.
- **Bài học:** điền khi xong.

## 23/12 — Tú — Roboflow chia ngẫu nhiên, không chia theo trận

- **Vấn đề:** sau khi Add to Dataset, Roboflow tự chia 70/20/10 ngẫu nhiên:
  train 1.415 / valid 404 / test 202. Kiểm tra thì thấy ảnh lô Kento Momota
  (đáng lẽ là tập test) đang nằm ở cả `train` lẫn `valid`.
- **Các lựa chọn:** sửa lại split bằng tay trên Roboflow / dùng tag rồi lọc /
  bỏ qua split của Roboflow, tự chia lại theo tên file lúc đọc dữ liệu.
- **Chọn gì, vì sao:** tự chia lại theo tên file. Không phải click 2.021 lần,
  nhóm tự kiểm soát được, và chạy lại lúc nào cũng ra kết quả y hệt.
- **Kết quả:** `buoc1_doc_nhan.py` gộp cả 3 thư mục rồi chia theo trận:
  train 1.496, val 246, test 279. Phát hiện thêm 61 ảnh Null (60 ở tran05).
- **Sai ở đâu, sửa thế nào:** lần đầu nhận diện trận bằng chuỗi có dấu cách
  ("Alwi Farhan") nên chạy lỗi, vì Roboflow đổi dấu cách thành gạch ngang khi
  xuất. Sửa bằng cách chuẩn hóa tên file trước khi so sánh.
- **Bài học:** đừng tin cách chia sẵn của công cụ. Kiểm tra bằng một ví dụ cụ
  thể (tra một ảnh tập test xem nó nằm ở đâu) thì phát hiện ngay.
