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

## 27/12 — Tú — Hàm tạo đáp án và hàm lấy điểm chưa khớp ngược nhau

- **Vấn đề:** hai hàm này phải khớp ngược nhau: tạo đốm Gaussian ở `(100, 50)` thì
  `lay_diem` phải trả về đúng `(100, 50)`. Thử 500 nhãn ngẫu nhiên: sai số trung vị
  0,596 px, nhưng **lớn nhất 2,553 px**.
- **Các lựa chọn:** bỏ qua vì 2,5 px cũng nhỏ / tăng bán kính lấy trung bình quanh
  đỉnh / dò nguyên nhân trước đã.
- **Chọn gì, vì sao:** dò nguyên nhân trước. Chưa biết sai ở đâu mà đã chỉnh tham số
  thì chỉ là may rủi. Chia 500 nhãn theo khoảng cách tới mép ảnh để xem.
- **Kết quả:** sai số chỉ lớn ở nhãn sát mép ảnh. Cách mép dưới 5 px: trung vị 1,83 px;
  cách mép trên 20 px: trung vị 0,244 px. Nguyên nhân: đốm Gaussian bị mép ảnh cắt mất
  một nửa nên tính tâm bị kéo lệch vào trong. Tăng bán kính 2 lên 4: trung vị
  0,596 -> **0,264 px**.
- **Sai ở đâu, sửa thế nào:** đo thử bán kính 1 đến 6 thì thấy càng to trung vị càng
  tốt nhưng sai số lớn nhất càng tệ (bán kính 6: trung vị 0,061 mà lớn nhất 3,868 px),
  vì mép bị cắt nhiều hơn. Chọn 4 là chỗ cân bằng.
- **Bài học:** thông tin sát mép ảnh mất thật, không sửa được bằng code. Và một con số
  trung bình đẹp có thể che giấu một nhóm nhỏ sai nặng, phải chia nhóm ra mà xem.

## 27/12 — Tú — Suýt commit 113 MB dữ liệu vào repo

- **Vấn đề:** 8 file `.npz` ảnh đã cắt (113 MB) đặt trong thư mục `Data/`. `.gitignore`
  chỉ chặn `du_lieu/*`, không chặn `Data/`, nên `git status` hiện `?? Data/`. Bấm
  "Commit all" trong GitHub Desktop là toàn bộ chui vào lịch sử repo.
- **Các lựa chọn:** đổi tên thư mục thành `du_lieu/cat/` cho đúng quy ước nhóm / thêm
  `Data/` vào `.gitignore` / để nguyên rồi nhớ đừng commit.
- **Chọn gì, vì sao:** thêm `Data/` vào `.gitignore`. Nhanh nhất và không đụng vào dữ
  liệu. Bỏ cách "nhớ đừng commit" vì đó là chỗ dễ quên nhất.
- **Kết quả:** `git status` không còn thấy `Data/`.
- **Sai ở đâu, sửa thế nào:** còn treo — tên thư mục chưa khớp quy ước nhóm.
  `BAN_GIAO.md` ghi `du_lieu/cat/`, nên các đoạn code mẫu trong đó chạy sẽ không tìm
  thấy file. Cần thống nhất lại một tên.
- **Bài học:** file nặng lọt vào lịch sử Git thì rất khó gỡ, phải viết lại lịch sử và
  cả nhóm phải clone lại. Xem `git status` trước mỗi lần commit.

## 27/12 — Tú — Bắt U-Net học thuộc 20 ảnh trước khi train thật

- **Vấn đề:** train thật 1.207 ảnh mất 2 đến 4 tiếng trên CPU. Cần biết code có lỗi
  không trước khi bỏ ngần ấy thời gian.
- **Các lựa chọn:** train thẳng rồi xem kết quả / bắt model học thuộc đúng 20 ảnh trước.
- **Chọn gì, vì sao:** học thuộc 20 ảnh. Không thuộc nổi 20 ảnh thì chắc chắn code có
  lỗi, biết sau 4 phút thay vì 4 tiếng. Cố tình không dùng augmentation và không có tập
  val: ở phép thử này học thuộc lòng là dấu hiệu tốt, không phải dấu hiệu xấu.
- **Kết quả:** ĐẠT. Sai số trung vị **0,35 px** sau 120 vòng, bám sát trần lý thuyết
  0,264 px của chính hai hàm mã hoá. Nghĩa là đáp án đặt đúng chỗ, hai kênh ảnh không
  bị đảo, hàm phạt viết đúng.
- **Sai ở đâu, sửa thế nào:** bất ngờ là 10 vòng đầu điểm phạt giảm 13 lần (0,366 ->
  0,028) mà sai số vẫn 45 px; vòng 20 đến 40 điểm phạt vẫn giảm đều mà sai số còn tăng
  (45 -> 75 px). Mãi vòng 60 mới vỡ oà (13,97 -> 1,81 px). Lý do: giai đoạn đầu model
  mới chỉ học được "tô gần hết bản đồ màu đen", đủ để hạ điểm phạt nhưng chưa vẽ nổi
  cái đốm nào, nên `argmax` chỉ vớ được vệt nhiễu.
- **Bài học:** điểm phạt (loss) không phải thước đo thật. Phải luôn in kèm sai số pixel
  hoặc mét. Nếu chỉ nhìn loss sẽ tưởng model học tốt ngay từ vòng 1 và không bao giờ
  phát hiện 50 vòng đầu nó chẳng làm được gì.

## 27/12 — Tú — CPU quá chậm để train, chuyển lên Colab

- **Vấn đề:** đo từ phép thử trên, 1 vòng với 1.207 ảnh mất khoảng 2,5 phút. 50 vòng
  là 2 tiếng, 100 vòng là 4 tiếng. Phải train hai lần (có và không có đường nối tắt)
  nên thành 4 đến 8 tiếng. Còn 2 ngày tới hạn nộp.
- **Các lựa chọn:** train trên máy nhưng giảm số vòng xuống 20-30 / đưa lên Google Colab
  dùng GPU miễn phí / thu nhỏ model cho nhẹ.
- **Chọn gì, vì sao:** Colab. Trên GPU rút còn khoảng 10 đến 20 phút mỗi lần. Hai cách
  kia đều làm hỏng chất lượng model chỉ để tiết kiệm thời gian máy, trong khi GPU miễn
  phí có sẵn.
- **Kết quả:** chưa làm.
- **Cần kiểm tra:** bản nộp vẫn phải chạy được trên máy không GPU. Đã đo **37 ms mỗi
  ảnh** trên CPU, video 10 phút (3.000 khung ở 5 khung/giây) mất khoảng 2 phút. Không vi
  phạm đề bài: train trên GPU và chạy trên CPU là hai việc khác nhau.
- **Bài học:** đo tốc độ trước khi train, không phải sau. Phép thử 20 ảnh cho luôn con
  số để ước lượng thời gian train thật.
