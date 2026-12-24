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

## 23/12 — Tú — Chạy lại buoc1 báo lỗi không tìm thấy `_annotations.coco.json`

- **Vấn đề:** chạy `python xu_ly_anh/buoc1_doc_nhan.py` thì lỗi ở dòng
  `read_text(...)`: thư mục `du_lieu/export/giai_nen/` không còn trên máy
  (có thể đã bị xóa/di chuyển sau lần chạy trước). Code không sai.
- **Các lựa chọn:** sửa code cho trỏ vào chỗ khác / giải nén lại file zip
  Roboflow vào đúng chỗ code chờ.
- **Chọn gì, vì sao:** giải nén lại `hahahaha.v1i.coco.zip` (trong Downloads)
  vào `du_lieu/export/giai_nen/`, vì `nhan.csv` lưu đường dẫn ảnh theo chỗ này,
  đổi chỗ thì các bước sau sẽ không tìm thấy ảnh.
- **Kết quả:** chạy lại ra y hệt lần trước: 2.021 ảnh, train 1.496 / val 246 / test 279.
- **Sai ở đâu, sửa thế nào:** dữ liệu nằm ngoài Git (`.gitignore`), nên mất là
  phải tự giải nén lại.
- **Bài học:** dòng cuối của lỗi Python (`FileNotFoundError`...) cho biết nguyên
  nhân; xem nó trước. README nên ghi rõ bước "giải nén zip vào `du_lieu/export/giai_nen/`".

## 24/12 — Tú — Trừ nền bằng trung vị (`buoc2_tru_nen.py`)

- **Vấn đề:** cần làm nổi người chơi, bỏ bớt sân, vạch và chữ quảng cáo.
- **Các lựa chọn:** MOG2 / trung bình / trung vị nhiều ảnh cùng trận. Khi trừ:
  đổi sang xám rồi trừ / trừ từng kênh màu rồi lấy kênh khác nhiều nhất.
- **Chọn gì, vì sao:** trung vị, vì MOG2 cần khung liên tiếp còn trung bình bị áo
  sáng kéo lệch. Trừ từng kênh màu, vì áo và sân có thể khác màu mà cùng độ sáng.
- **Kết quả:** chạy đủ 8 trận, mỗi trận 100 ảnh. Nhìn bằng mắt, sân trống không còn
  VĐV. Độ sáng ảnh hiệu (thang 0-255, đo trên 3 ảnh mỗi trận): quanh A 49,5–82,4;
  cả ảnh 4,8–10,3.
- **Sai ở đâu, sửa thế nào:** ảnh hiệu vẫn còn bóng dưới chân, VĐV bên kia lưới,
  khán giả, bảng điểm, chữ watermark. Bước cắt nửa sân sẽ bỏ phần lớn ngoài sân.
- **Bài học:** trừ nền chỉ cho biết "chỗ này khác sân trống", không biết đó là ai.
  Vì vậy vẫn cần model để tìm chân A.

## 24/12 — Tú — Cho `buoc2_tru_nen.py` chạy được với video

- **Vấn đề:** video có cận cảnh, replay mà không có nhãn Null để bỏ. Lẫn vào thì
  ảnh sân trống bị sai.
- **Các lựa chọn:** tự chọn đoạn bằng tay / tự lọc bằng độ khớp vạch sân (`frame_score`).
- **Chọn gì, vì sao:** tự lọc, ngưỡng 0,7. Trên 100 khung của `video/2.mp4`, khung đúng
  góc quay khớp từ 0,97, khung khác cao nhất 0,40, nên 0,7 nằm giữa khoảng trống.
- **Kết quả:** dùng 49/100 khung để tạo sân trống; trừ nền 143/299 khung (5 khung/giây).
  Chạy lại 8 trận, bảng số vẫn như cũ.
- **Sai ở đâu, sửa thế nào:** tìm sân trên 15 khung mất khoảng 34 giây. Sửa: khung nào
  đã khớp sân tìm được thì không tìm lại.
- **Bài học:** ngưỡng mới dựa trên một video 60 giây. Cần thử thêm một trận dài > 10 phút.

## 24/12 — Tú — Cắt nửa sân A (`buoc3_cat_san.py`)

- **Vấn đề:** cắt nửa sân gần về 320 × 192, cần góc sân của cả 8 trận.
- **Các lựa chọn:** click góc bằng tay / tự tìm sân trên từng ảnh / tự tìm trên ảnh sân trống.
- **Chọn gì, vì sao:** tìm trên ảnh sân trống, vì không có người che vạch.
- **Kết quả:** đủ 8 trận, độ khớp 0,995–1,000. 1.960 nhãn đều nằm trong khung cắt;
  đổi điểm sang ảnh cắt rồi đổi ngược lại lệch dưới 0,001 pixel. Dữ liệu ở `du_lieu/cat/`.
- **Sai ở đâu, sửa thế nào:**
  - tran08 lúc đầu không tìm được sân (0,78), vì máy ghép nhầm vào khán đài và biển
    quảng cáo. Sửa: không thấy thì che 30% phía trên ảnh rồi tìm lại, được 0,995.
  - 10 ảnh có nhãn nhưng quay từ góc khác (7 ở tran02, 3 ở tran07), góc sân không đúng
    cho chúng. Đánh dấu bằng cột `khop_san` < 0,7, chưa xóa.
  - tran02 ảnh 0150: đúng góc quay nhưng nhãn không nằm ở VĐV. Cần sửa tay.
  - 61 ảnh Null (60 ở tran05, 1 ở tran03) thật ra đều thấy rõ A. Chưa sửa.
- **Bài học:** đổi nhãn sang mét rồi xem điểm nào vô lý là cách tìm nhãn sai rất nhanh.

## 24/12 — Tú — Sắp lại xử lý ảnh: góc sân → trừ nền → cắt sát nửa sân gần

- **Vấn đề:** bản trước trừ nền rồi mới tìm góc, và khung cắt trùm gần cả sân bên kia.
- **Các lựa chọn:** khung cắt nâng thêm 1,9 m để giữ đầu A / cắt sát từ lưới đến vạch cuối gần.
- **Chọn gì, vì sao:** cắt sát, vì model chỉ cần tìm chân, và bớt được VĐV bên kia.
  Tìm góc trước thì biết ảnh nào sai góc quay để bỏ trước khi tạo sân trống.
  Ba file mới: `buoc2_tim_goc.py`, `buoc3_tru_nen.py`, `buoc4_cat_san.py`
  (thay `buoc2_tru_nen.py`, `buoc3_cat_san.py`). Cả ba chạy được với video.
- **Kết quả:** đủ 8 trận và `2.mp4`. 2.005/2.021 ảnh dùng được; bỏ 10 ảnh khác góc quay
  và 6 ảnh có nhãn ngoài vùng cắt (đều ở tran02).
- **Sai ở đâu, sửa thế nào:** tran08 bị ghép nhầm vào khán đài mà vẫn được 40/40 phiếu,
  vì khán đài cũng đứng yên. Sửa: bắt vạch cuối gần phải nằm ở nửa dưới ảnh.
- **Bài học:** nhiều phiếu chưa chắc đúng, nếu mọi khung cùng sai một kiểu. Phải nhìn ảnh.
