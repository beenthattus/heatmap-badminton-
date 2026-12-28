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

## 25/12 — Tú — Bản đầu của model Random Forest

- **Vấn đề:** một ảnh có hơn 120.000 con số mà chỉ có 1.207 ảnh train, phải rút gọn.
- **Các lựa chọn** (sai số trung vị trên tran06): ảnh xám 40×24: 1,438 m / ảnh hiệu 40×24:
  0,308 m / ảnh hiệu 40×24 thêm lật ngang: 0,286 m / tổng sáng theo hàng và cột, có lật: 0,211 m /
  gộp hai cách cuối: 0,197 m.
- **Chọn gì, vì sao:** tổng sáng theo hàng và cột (112 con số). Kém bản gộp rất ít mà
  đơn giản hơn nhiều và giải thích được.
- **Kết quả:** trên val sai số trung vị 0,206 m, 88,6% ảnh sai dưới 0,5 m. Đoán bừa vị trí
  trung bình thì được 0,941 m và 21,5%. Chưa chấm trên test.
- **Sai ở đâu, sửa thế nào:** 8/246 ảnh sai hơn 1 m. Chưa tìm nguyên nhân.
- **Bài học:** ảnh xám làm model học theo màu áo, màu sân từng trận nên sang trận mới là hỏng.
  Đây là phỏng đoán, nhưng cho thấy bước trừ nền có ích thật.

## 25/12 — Tú — Random Forest lỗi `__file__` trên Colab

- **Vấn đề:** dán `random_forest.py` vào Colab thì báo `NameError: name '__file__' is not defined`.
- **Các lựa chọn:** tải cả dự án lên rồi chạy `!python ...` / viết notebook chạy độc lập.
- **Chọn gì, vì sao:** notebook `random_forest_colab.ipynb`, vì chỉ cần thêm 6 file `.npz`.
- **Kết quả:** chạy lần lượt các ô trên máy Tú ra đúng điểm cũ (0,206 m; 88,6%). Chưa chạy trên Colab.
- **Bài học:** `__file__` chỉ có khi chạy cả file `.py`, trong ô notebook thì không có.

## 25/12 — Tú — Random Forest dùng cả 8 trận

- **Vấn đề:** nhóm muốn train bằng cả tran01–08, nhưng khi đó không còn trận lạ để chấm.
- **Các lựa chọn:** chấm trên ảnh đã học (điểm cao giả) / chấm xoay vòng: giấu 1 trận, học 7 trận.
- **Chọn gì, vì sao:** chấm xoay vòng rồi mới train bản cuối bằng cả 8 trận. Dùng hết dữ liệu
  mà vẫn có điểm thật.
- **Kết quả:** 1.729 ảnh, sai số trung vị 0,188 m, 89,2% ảnh sai dưới 0,5 m. Đoán vị trí trung bình
  được 1,036 m và 18,7%.
- **Sai ở đâu, sửa thế nào:** lần đầu tran07 sai 1,017 m vì chữ watermark sáng trong ảnh hiệu.
  Thử 4 cách lọc, chọn phép mở 5×5 (xóa nét mảnh): tran07 còn 0,362 m, vẫn kém các trận khác.
- **Bài học:** chỉ chấm trên tran06 thì không thấy lỗi này. Vì đã chọn cách lọc dựa trên 8 trận
  nên điểm có thể hơi lạc quan. U-Net và CNN phải chấm cùng cách thì so sánh mới công bằng.

## 25/12 — Tú — Random Forest in sai số val và test

- **Vấn đề:** điểm chấm xoay vòng khó đọc, nhóm muốn thấy thẳng sai số val và test.
- **Chọn gì, vì sao:** học tran01–05, val tran06, test tran07–08, in sai số trung bình (mét).
  Sau đó train bản cuối bằng cả 8 trận để dùng.
- **Kết quả:** sai số val 0,278 m, sai số test 0,450 m.
  Sau đó đổi sang in bằng pixel trên ảnh đã cắt 320 × 192: val 9,40 px, test 16,22 px.
- **Sai ở đâu, sửa thế nào:** test cao hơn val, nghi do tran07 có chữ watermark. Test không còn
  hoàn toàn "sạch" vì cách lọc chữ được chọn khi đã nhìn điểm tran07.
- **Bài học:** sai số trung bình cao hơn trung vị vì vài ảnh sai nặng kéo lên.

## 25/12 — Tú — Random Forest in tiến trình train giống CNN

- **Vấn đề:** muốn Random Forest in từng dòng loss và sai số val như bản CNN, nhưng Random Forest không có epoch.
- **Các lựa chọn:** (a) in số epoch cho giống CNN dù không có thật; (b) in theo số cây.
- **Chọn gì, vì sao:** (b), trồng dần từng 10 cây (`warm_start`), đo loss và sai số val sau mỗi lần, giữ số cây tốt nhất trên val.
- **Kết quả:** val từ 10,52 px (10 cây) xuống 9,40 px (200 cây), test 16,22 px, y như trước khi sửa.
- **Bài học:** từ khoảng 50 cây trở đi gần như không giảm nữa. Muốn tốt hơn phải đổi đặc trưng hoặc dữ liệu, không phải thêm cây.

## 25/12 — Tú — Chạy Random Forest trên video và vẽ heatmap (`chay_video.py`)

- **Vấn đề:** cần đi từ video thô ra heatmap bằng một lệnh, và biết khi nào không nên tin model.
- **Các lựa chọn:** dùng hết mọi khung; hoặc bỏ các khung có độ tin cậy thấp.
- **Chọn gì, vì sao:** bỏ khung có độ tin cậy dưới 0,5. Đo trên tran06, 07, 08 (bản chỉ học tran01–05):
  còn 87% số ảnh, tỉ lệ ảnh lệch quá 30 px giảm từ 10,2% xuống 0,7%.
- **Kết quả:** `2.mp4` (60 giây) chạy mất 36 giây, xét 299 khung: bỏ 156 cận cảnh/replay, bỏ 14 không chắc, dùng 129 (43%).
  Xem 24 khung rải đều: 21 chấm xanh đều ở sát chân A, 3 chấm đỏ đã bị loại.
- **Sai ở đâu, sửa thế nào:** chưa có lọc quỹ đạo. Chưa thử trận dài trên 10 phút và video camera cố định.
- **Bài học:** model biết lúc nào nó không chắc thì hữu ích gần bằng model đoán đúng hơn.

## 25/12 — Tú — `chay_video.py` hiện trực tiếp video bám chân và heatmap

- **Vấn đề:** chương trình chỉ xuất ảnh và video sau khi chạy xong, không thấy được heatmap hình thành thế nào.
- **Chọn gì, vì sao:** mở một cửa sổ bằng `cv2.imshow`: trái là video, phải là heatmap vẽ lại sau mỗi điểm mới.
  Không dùng thêm thư viện. Tắt cửa sổ thì chương trình vẫn tính nốt, để heatmap cuối luôn đủ cả video.
- **Kết quả:** heatmap cuối giống hệt bản cũ từng pixel, kể cả khi tắt cửa sổ giữa chừng.
  Mỗi khung mất khoảng 0,22 giây, gần kịp tốc độ thật (0,2 giây). Trước khi cửa sổ hiện phải chờ khoảng 27 giây để tìm sân.
- **Bài học:** hai chỗ tốn thời gian nhất mỗi khung là kiểm tra góc quay và vẽ heatmap (mỗi việc khoảng 0,09 giây), không phải model (0,05 giây).

## 25/12 — Tú — Làm mượt video trong `chay_video.py`

- **Vấn đề:** cửa sổ chỉ hiện 5 khung/giây nên giật, mà mỗi khung lại tính mất 0,22 giây.
- **Các lựa chọn:** (a) tính xong hết rồi mới chiếu; (b) vừa tính ngầm vừa chiếu.
- **Chọn gì, vì sao:** (b), vì video dài không phải chờ lâu. Model vẫn đoán 5 lần/giây, cửa sổ hiện 30 khung/giây,
  giữa hai lần đoán chấm trượt dần từ điểm cũ sang điểm mới.
- **Kết quả:** `2.mp4` hiện đủ 834 khung ở 29,8 khung/giây. Chờ cửa sổ hiện 17–26 giây. Heatmap cuối giống hệt bản cũ.
- **Sai ở đâu, sửa thế nào:** lần đầu hình đứng 5,8 giây ở đoạn cận cảnh dài. Nguyên nhân là `img.min(axis=2)` trong
  `tim_san.py` chậm; đổi sang `cv2.min`, kết quả y hệt trên 38 ảnh, kiểm tra góc quay từ 63 còn 19 ms/khung.
  `predict` cũng nhanh hơn (12 ms) nhờ `check_input=False`. Clip thử 1280×720 vẫn đứng 1,3 giây ở đoạn cận cảnh.
- **Bài học:** đo xem chỗ nào chậm trước khi sửa. Chỗ chậm nhất không phải model.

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

## 28/12 — Tú — Notebook Colab hỏng vì thiếu ký tự xuống dòng

- **Vấn đề:** mở notebook trên Colab thì mọi ô code dính liền thành một dòng dài,
  ô nào cũng báo `SyntaxError: invalid syntax`.
- **Các lựa chọn:** sửa tay từng ô trên Colab / tìm nguyên nhân rồi tạo lại file.
- **Chọn gì, vì sao:** tìm nguyên nhân. Sửa tay thì lần sau tạo file mới lại hỏng y hệt.
- **Kết quả:** file `.ipynb` thực chất là JSON, mỗi ô code lưu thành một danh sách dòng,
  và **mỗi dòng bắt buộc kết thúc bằng `\n`**. Lúc tạo file đã dùng `split("\n")`, thao
  tác này cắt bỏ luôn ký tự đó. Colab nối các phần tử lại mà không chèn gì vào giữa.
- **Sai ở đâu, sửa thế nào:** đáng trách nhất là **có kiểm tra cú pháp mà vẫn lọt**.
  Phép kiểm tra nối các dòng lại **có chèn `\n` vào giữa** rồi mới kiểm tra, tức là
  kiểm tra một thứ khác với thứ Colab thực sự đọc. Sau khi sửa, kiểm tra lại bằng cách
  tải file từ `raw.githubusercontent.com` về rồi mới mở.
- **Bài học:** một phép kiểm tra chỉ có giá trị khi nó kiểm tra **đúng cái mà máy sẽ
  thực sự dùng**. Kiểm tra trên bản sao đã chỉnh cho dễ thì chỉ tạo cảm giác yên tâm giả.
  Cùng loại sai với điều `BAN_GIAO.md` mục 4 cảnh báo về hàm tiền xử lý.

## 28/12 — Tú — Tin nhầm một lệnh hỏng, chạy hai bản train đè lên nhau

- **Vấn đề:** lần train 60 vòng bị máy ngủ, vòng 18 "mất" 24.777 giây. Kiểm tra tiến
  trình bằng PowerShell thì không thấy gì, nên kết luận nó đã chết và khởi động lại.
- **Các lựa chọn:** tin kết quả rỗng là "không có tiến trình" / kiểm tra lại bằng
  lệnh khác trước khi kết luận.
- **Chọn gì, vì sao:** đã chọn tin ngay. Sai.
- **Kết quả:** lần train đầu **chưa hề chết**, máy ngủ rồi thức dậy chạy tiếp bình
  thường đến vòng 32. Trong khoảng 23:52 đến 00:00 có **hai tiến trình train chạy
  cùng lúc**, cùng ghi vào một file model. Bản tốt bị bản mới (vòng 1, 0,4386 m) ghi đè.
  Dùng `tasklist` thì ra đúng ngay.
- **Sai ở đâu, sửa thế nào:** cứu được nhờ đã **sao lưu file model trước khi chạy lại**.
  Bản sao lưu tình cờ bắt được vòng 19, còn tốt hơn vòng 13 định cứu.
- **Bài học:** một phép kiểm tra trả về "không có gì" có hai cách hiểu — *thật sự không
  có*, hoặc *phép kiểm tra hỏng*. Phải phân biệt được hai cái đó trước khi hành động.
  Và luôn sao lưu thứ đang hoạt động trước khi chạy đè lên nó.

## 28/12 — Tú — Hàm predict chia giá trị ảnh cho 255 hai lần

- **Vấn đề:** đóng gói U-Net thành hàm `predict()` theo giao diện chung, chạy thử trên
  64 ảnh val thì sai số **181 px**, độ tin cậy **0,03**.
- **Các lựa chọn:** nghĩ model dở rồi đi train lại / dò xem đầu vào có đúng không.
- **Chọn gì, vì sao:** dò đầu vào trước, vì model đã đạt 0,0897 m trên chính tập val đó
  vài phút trước. Model không thể tự nhiên dở đi.
- **Kết quả:** hàm `dua_vao_model` chia giá trị ảnh cho 255. Lúc train đưa vào ảnh số
  nguyên 0-255 nên đúng. Nhưng giao diện `predict()` ở `claude.md` mục 6 quy định đầu
  vào **đã là 0-1**, nên bị chia lần thứ hai, giá trị tụt còn 0-0,004. Thêm tham số
  `chia` cho hàm đó. Sai số về **3,06 px**.
- **Sai ở đâu, sửa thế nào:** model **không báo lỗi gì cả** — vẫn chạy, vẫn trả về toạ
  độ, chỉ là toạ độ rác. Thứ chỉ đúng hướng là **con số độ tin cậy 0,03**: nó nói
  "tôi chẳng thấy gì". Nếu hàm chỉ trả về x, y thì đã đi chỉnh model, sai hướng hoàn toàn.
- **Bài học:** đây đúng cái bẫy `BAN_GIAO.md` mục 4 cảnh báo, chỉ khác chỗ xảy ra.
  Và nó cho thấy **vì sao giao diện chung phải trả về cả độ tin cậy**, không chỉ toạ độ:
  độ tin cậy là thứ phân biệt "model đoán sai" với "model không nhìn thấy gì".

## 28/12 — Tú — Suýt xoá mất file của Nam Phong vì trùng tên

- **Vấn đề:** viết một file `chay_video.py` để chạy thử đường ống video ra heatmap.
  Không biết Nam Phong đã push một file **đúng tên đó** lúc 16:31 cùng ngày, và máy
  vừa `git pull` về. Ghi đè mất.
- **Các lựa chọn:** không có — phải khôi phục.
- **Chọn gì, vì sao:** `git checkout -- chay_video.py` lấy lại bản trong Git.
- **Kết quả:** khôi phục nguyên vẹn, không mất gì. Bản tự viết cất ra ngoài dự án, bỏ.
- **Sai ở đâu, sửa thế nào:** hai lỗi. Một là **tạo file mới mà không xem trong repo đã
  có file tên đó chưa**. Hai là lấn sang phần việc của người khác: `claude.md` mục 3 ghi
  rõ phần ghép chương trình là của Vũ, Tùng, Thanh Phong.
- **Bài học:** Git cứu được lần này vì file đã được commit. Nếu Nam Phong chưa push thì
  mất trắng. Trước khi tạo file mới, chạy `ls` hoặc `git status` xem đã có gì.

## 28/12 — Tú — Thí nghiệm đường nối tắt (skip connection)

- **Vấn đề:** `claude.md` mục 7 yêu cầu so sánh U-Net có và không có đường nối tắt.
- **Các lựa chọn:** train trên CPU máy cá nhân (khoảng 1,7 tiếng mỗi bản) / train trên
  GPU Colab (khoảng 16 phút mỗi bản).
- **Chọn gì, vì sao:** Colab. Không phải để tiết kiệm 3 tiếng, mà để **được quyền làm
  lại**: trên CPU mà train hỏng một lần là mất nguyên buổi. Giữ **mọi thứ khác y hệt**
  giữa hai lần — cùng dữ liệu, 100 vòng, cùng tốc độ học, cùng hạt giống ngẫu nhiên.
  Chỉ đổi đúng một tham số.
- **Kết quả:**

  | Bản | Số trọng số | Vòng tốt nhất | Sai số trung vị (val) | Tỉ lệ < 0,5 m |
  | :--- | ---: | ---: | ---: | ---: |
  | Có nối tắt | 473.569 | 48 | **0,0855 m** | 98,8% |
  | Không nối tắt | 427.489 | 28 | 0,0920 m | 98,4% |

  Nối tắt giảm sai số **0,0065 m (7,1%)**, đổi lại tốn thêm 46.080 trọng số (10,8%).
  Đã tự chấm lại cả hai bằng `cham_diem.py`, không tin con số ghi sẵn trong file.
- **Sai ở đâu, sửa thế nào:** dòng chú thích in ra ở ô so sánh trong notebook **bị
  ngược** ("số dương = không nối tắt tốt hơn"), suýt dẫn đến kết luận ngược trong báo
  cáo. Công thức `chênh = sai_số(không nối tắt) − sai_số(có nối tắt)` nên số dương
  nghĩa là **có nối tắt tốt hơn**. Đã sửa.
- **Bài học:** phát hiện đáng giá hơn con số 7,1% là **đường học**. Bản không nối tắt
  chạm đáy ở vòng 28 rồi đứng yên suốt 72 vòng còn lại; bản có nối tắt vẫn khá lên đến
  vòng 48. Nối tắt không chỉ cho kết quả tốt hơn, nó còn cho model **khả năng học tiếp**.

---

## 28/12 — Chạy thử trên trận lạ: model bám nhầm vào logo TikTok

- **Vấn đề:** chạy cả chương trình trên `trantest.mp4` (clip 1 phút, 576×576, Japan Open
  — **không nằm trong 8 trận dữ liệu**). Phần lớn khung đúng, nhưng 3 khung liên tiếp
  ở giây 1,4–1,8 cho **cùng một toạ độ** `(5,78 m; 13,25 m)` = góc cuối sân bên phải,
  trong khi VĐV đang ở giữa sân bên trái. Độ tin cậy 0,60, **lọt qua ngưỡng 0,5**.
- **Các lựa chọn để tìm nguyên nhân:** đoán rồi sửa / in ra đúng thứ model nhìn thấy
  (hai kênh đầu vào) và bản đồ nhiệt nó trả về.
- **Chọn gì, vì sao:** in ra. Đoán thì không bao giờ biết mình đoán sai.
- **Kết quả:** hai nguyên nhân chồng lên nhau, đo được bằng số:

  1. **VĐV nhảy đập gần lưới.** `tinh_khung_cat` đặt mép trên khung cắt **đúng đường
     lưới**, không chừa khoảng trống phía trên (xem chú thích trong
     `xu_ly_anh/buoc4_cat_san.py`). Khi nhảy, model chỉ còn thấy **từ đùi trở xuống**.
     Đỉnh bản đồ nhiệt tụt từ 0,92 (bình thường) xuống **0,60**.
  2. **Logo TikTok trôi vào góc dưới-phải khung cắt.** Logo này **di chuyển**, nên ảnh
     sân trống (trung vị) không xoá được nó. Trong kênh 1 (ảnh hiệu) vùng đó sáng
     **0,765**, so với 0,05 ở các giây khác. Model được dạy tìm "vệt sáng chuyển động
     trên mặt sân" → nó chọn cái logo.

  Nói cách khác: bằng chứng thật yếu đi *đúng lúc* một bằng chứng giả mạnh hiện ra.

  Tốc độ di chuyển suy ra: **21,4 m/s** (1,2s → 1,4s) và **24,1 m/s** (1,8s → 2,0s).
  Các khung bình thường chỉ 1,8–5,5 m/s.
- **Sai ở đâu, sửa thế nào:** ban đầu tôi báo sai là "lỗi ở giây 1,2". Khung 1,2s tôi
  lấy tay ra xem **không phải khung chương trình dùng** (nó trượt `frame_score`). Phải
  chạy lại đúng vòng lặp của `chay_video.py` mới tìm ra 1,4–1,8s.
  Không sửa model. Dùng **lọc quỹ đạo** (`claude.md` mục 5.4): ngưỡng 7 m/s loại sạch
  cả ba khung, không phải train lại gì.
- **Bài học:** độ tin cậy cao **không có nghĩa là đúng** — nó chỉ nói "chỗ này giống
  thứ tôi được dạy nhất". Model không có khái niệm thời gian, nên một khung nhìn riêng
  lẻ thì cái logo là câu trả lời hợp lý. Chỉ khi **đặt các khung cạnh nhau** mới thấy
  vô lý: không ai chạy 21 m/s. Đây đúng là lý do bài học Search có mặt trong môn này —
  liên hệ AI Agent: đoán từng ảnh = *simple reflex agent*, thêm lịch sử = *model-based*.

---

## 28/12 — Suýt kết luận ngược vì chấm điểm nhầm model

- **Vấn đề:** bắt đầu viết báo cáo, cần số liệu Random Forest để so với U-Net. Tôi nạp
  `model_da_train/random_forest.joblib` rồi chấm trên tran06 bằng `cham_diem.py`.
  Kết quả: **0,073 m**, tốt hơn U-Net (0,085 m). Định viết "Random Forest chính xác
  hơn U-Net" vào báo cáo.
- **Các lựa chọn:** tin con số vừa đo / đọc mã nguồn xem file model đó được train
  thế nào.
- **Chọn gì, vì sao:** đọc mã nguồn. Kết quả trái với mong đợi thì phải kiểm tra lại
  cách đo trước, chứ không phải kiểm tra lại mong đợi.
- **Kết quả:** `random_forest.py` dòng 159–161 train **bản cuối bằng cả 8 trận**, kèm
  đúng câu ghi chú của Nam Phong: *"Không chấm lại bản này, vì nó đã học cả val và
  test, sai số sẽ thấp giả."* Tức model đã **học thuộc tran06**.

  Tôi train lại bản chỉ học 5 trận train, dùng chính các hàm của Nam Phong, không ghi
  đè file model của bạn ấy. Cùng tập val tran06, 246 ảnh:

  | Bản Random Forest | Trung vị | < 0,5 m |
  | :--- | ---: | ---: |
  | Học cả 8 trận | 0,073 m | 96,3% |
  | **Chỉ học 5 trận** | **0,179 m** | **88,2%** |

  Chênh 2,5 lần. Sự thật là **U-Net chính xác hơn Random Forest 2,1 lần**
  (0,085 so với 0,179 m), ngược hẳn với con số ban đầu.
- **Sai ở đâu, sửa thế nào:** sai ở chỗ tôi chấm điểm một file model mà **không hỏi
  file đó được train bằng dữ liệu nào**. Thước đo đúng, dữ liệu đúng, nhưng model sai.
  Sửa bằng cách train lại bản chỉ học tập train rồi mới chấm. Trong báo cáo mục 6.4 có
  nêu thẳng cả hai con số và lý do chênh lệch.
- **Bài học:** train bản cuối bằng toàn bộ dữ liệu là **đúng** — nhiều dữ liệu thì chạy
  trên video lạ sẽ tốt hơn. Sai là ở chỗ đem chính bản đó đi chấm điểm. Hai việc này
  phải tách bạch: **một model để báo cáo con số, một model để đem nộp.**
  Và điều cứu tôi không phải sự cẩn thận, mà là **dòng ghi chú Nam Phong để lại trong
  code**. Viết một câu giải thích lúc đó tốn 10 giây, hôm nay nó chặn được một kết
  luận sai trong báo cáo nộp thầy.

---

## 28/12 — Bàn giao mục 6: thứ tự hai bộ lọc quyết định kết quả

- **Vấn đề:** viết hướng dẫn mục 6 (lọc quỹ đạo) cho Tùng và Thanh Phong. Tôi tự viết
  thử hai hàm `cat_doan` và `loc_toc_do` rồi chạy trên `thu_2phut.mp4` để kiểm tra con
  số trước khi bàn giao. Lần chạy đầu ra **1 đoạn** và loại **10 điểm** — khác hẳn con
  số 8 cặp vượt 7 m/s mà tôi đã đo trước đó.
- **Các lựa chọn:** (a) coi 10 và 8 là cùng một thứ, chênh do làm tròn, bàn giao luôn;
  (b) tìm cho ra vì sao lệch.
- **Chọn gì, vì sao:** chọn (b). Con số trong file bàn giao là thứ hai bạn kia sẽ dùng
  để tự kiểm tra bài mình; sai số mẫu thì các bạn sẽ tưởng code mình hỏng.
- **Kết quả:** nguyên nhân là **thứ tự lọc**. Lần đầu tôi nạp dữ liệu thô (cả 600 khung,
  kể cả khung độ tin cậy thấp) rồi mới cắt đoạn. Nhưng `chay_video.py` dòng 80 lọc
  `TIN_CAY` **trước**, nên danh sách điểm thật chỉ có 589 điểm, và 11 khung bị loại để
  lại **khe thời gian** — mà khe đó chính là dấu hiệu duy nhất để biết chỗ nào phải cắt
  đoạn.

  | Thứ tự chạy | Số đoạn | Số điểm bị loại |
  | :--- | ---: | ---: |
  | Cắt đoạn trước, lọc độ tin cậy sau | 1 | 10 (1,7%) |
  | **Lọc độ tin cậy trước, cắt đoạn sau** | **10** | **8 (1,4%)** |

  Thứ tự đúng cho 8 điểm, khớp chính xác với 8 cặp vượt 7 m/s đã đo trước đó.
- **Sai ở đâu, sửa thế nào:** sai ở chỗ tôi viết sẵn cả phần "cách kiểm tra" trong file
  bàn giao *trước khi* chạy thử, đoán rằng clip 2 phút chắc chắn có cận cảnh nên sẽ ra
  "vài chục đoạn". Chạy thật mới biết clip này **không có cận cảnh nào** — cả 600 khung
  đều qua `frame_score`. Đã sửa 4 chỗ trong `HUONG_DAN_MUC_6.md`: thay số đoán bằng số
  đo, thêm cảnh báo về thứ tự, thêm mục 9 "Kết quả mẫu để đối chiếu".
- **Bài học:** hai bộ lọc tưởng độc lập nhưng không phải — bộ lọc độ tin cậy **tạo ra
  thông tin đầu vào** cho bộ lọc quỹ đạo (các khe thời gian). Bài học rộng hơn: trong
  một chuỗi xử lý, bước bỏ dữ liệu đi không chỉ làm ít dữ liệu lại, nó còn **để lại dấu
  vết** mà bước sau có thể dùng. Và đừng viết phần "cách kiểm tra" trong tài liệu bàn
  giao bằng con số mình đoán; chạy thử rồi hãy viết.

---

## 28/12 — Cho người chạy tự chọn model, và hai lỗi lộ ra khi làm

- **Vấn đề:** `chay_video.py` cố định model ở dòng `from random_forest import predict`,
  kèm ghi chú "đổi model khác thì chỉ sửa dòng này". Nhưng bản trên GitHub — bản thầy
  sẽ tải về chạy — đang gọi Random Forest, là model **yếu nhất** trong ba (0,179 m so
  với 0,085 m của U-Net). Đổi dòng đó nghĩa là chốt model đem nộp, mà đó là quyết định
  của cả nhóm.
- **Các lựa chọn:** (a) đổi dòng đó sang U-Net rồi commit; (b) để nguyên; (c) cho người
  chạy **tự chọn** lúc chạy.
- **Chọn gì, vì sao:** chọn (c). Vừa không phải chốt model nào đem nộp, vừa cho thầy so
  ba model trên cùng một video bằng cách chạy ba lần. Làm được vì cả ba model đã có
  chung giao diện `predict(anh) -> x, y, do_tin_cay` từ đầu — đúng cái mà claude.md mục
  6 bắt buộc. Nếu ba nhóm viết ba kiểu gọi khác nhau thì không làm được việc này.
- **Kết quả:** thêm ô `MODEL` và hàm `chon_model()`. Chạy `python chay_video.py video.mp4`
  thì hiện menu 3 lựa chọn; ghi thêm số (`... video.mp4 2`) thì chạy thẳng, không hỏi;
  không có ai gõ phím thì tự chọn U-Net. Đã chạy thử cả 3 lựa chọn và một đoạn video
  12 giây từ thư mục khác, ra heatmap đúng, 60/60 khung.
- **Sai ở đâu, sửa thế nào:** làm việc này lộ ra **hai lỗi**.

  *Lỗi 1, trong file của tôi.* `predict_unet.py` ghi `MAC_DINH = Path("model_da_train")
  / "unet.pt"` — đường dẫn **tương đối**, nên chỉ chạy được khi đứng đúng trong thư mục
  gốc. Nam Phong (`random_forest.py`) và nhóm CNN (`predict_cnn.py`) đều dùng
  `Path(__file__).resolve().parent`, chỉ mình tôi sai. Lỗi này sẽ không bao giờ lộ ra
  khi tôi tự chạy, vì tôi luôn chạy từ thư mục gốc — chỉ lộ ra khi thầy chạy từ chỗ
  khác, lúc đó thì muộn rồi. Đã sửa sang đường dẫn tuyệt đối.

  *Lỗi 2, cách tôi sửa code.* Tôi sửa file bằng script thay chuỗi. Một phép thay thế
  tìm `args=(video, H, nen, hang_doi, kq))` nhưng chuỗi thật là
  `args=(video, H, nen, hang_doi, kq), daemon=True)`. Không khớp, và vì chỗ đó tôi quên
  đặt `assert` nên nó **im lặng không làm gì**. Các phép thay thế khác có `assert` thì
  chạy đúng, nên file vẫn hợp lệ cú pháp, vẫn chạy được, chỉ đổ lỗi lúc chạy tới dòng
  đó: `tinh() missing 1 required positional argument`.
- **Bài học:** sửa code bằng thay chuỗi thì **phải kiểm tra số lần khớp**, không khớp
  phải dừng và báo lỗi. Thay chuỗi thất bại trong im lặng nguy hiểm hơn thay chuỗi
  thất bại ồn ào, vì nó để lại một file trông vẫn đúng. Và lỗi đường dẫn tương đối dạy
  một điều rộng hơn: những lỗi chỉ lộ ra **trên máy người khác** thì chính mình không
  bao giờ gặp. Cách duy nhất để tìm là cố tình chạy khác đi — ở đây là chạy từ một
  thư mục khác.

---

## 28/12 — So sánh ba model trên cùng một video

- **Vấn đề:** cần video demo cho thấy ba model khác nhau thế nào khi chạy thật, không
  chỉ là bảng số trong báo cáo.
- **Các lựa chọn:** (a) chạy `chay_video.py` ba lần, mỗi lần một model, rồi ghép ba
  video lại; (b) viết một script chạy cả ba model trong **một lượt**.
- **Chọn gì, vì sao:** chọn (b). Chạy ba lần riêng thì mỗi lần `tao_nen` lấy một bộ
  khung khác nhau, nên ảnh sân trống khác nhau, vùng cắt có thể lệch. Ba model sẽ nhận
  ba ảnh hơi khác nhau và so sánh không còn công bằng. Chạy một lượt thì cả ba nhận
  **đúng cùng một mảng** `tien_xu_ly(khung, nen, kc)`. Tiện thể cũng nhanh hơn, vì bước
  tìm góc sân và tạo nền chỉ làm một lần.
- **Kết quả:** `so_sanh_3_model.py`, chạy 60 giây video hết 39 giây. Bố cục: một khung
  hình với ba chấm ba màu chồng lên nhau, ba heatmap cạnh nhau, và bảng số liệu cập
  nhật theo thời gian. Trong 299 khung xét, 156 là cận cảnh:

  | Model | Khung dùng | Bỏ vì không chắc |
  | :--- | ---: | ---: |
  | Random Forest | 132 | 11 |
  | CNN | 143 | **0** |
  | U-Net | 137 | 6 |

  Video cho thấy hai thứ mà bảng số trong báo cáo không nói được. Thứ nhất, **CNN không
  bỏ một khung nào** trong suốt video, vì `predict_cnn.py` luôn trả độ tin cậy 1,0 —
  nhìn cột "Đã bỏ" đứng im ở 0 là thấy ngay. Thứ hai, heatmap của U-Net có một đốm nằm
  **ngoài sân ở góc dưới phải**, đúng chỗ logo TikTok, còn hai model kia không có.
- **Sai ở đâu, sửa thế nào:** bản viết đầu tiên vẽ cả ba chấm lên cùng một ảnh rồi dùng
  ảnh đó cho cả ba video riêng, nên video "của Random Forest" lại hiện cả chấm của CNN
  và U-Net. Sửa bằng cách tạo `anh_rieng = [khung.copy() for _ in models]`, mỗi model
  chỉ vẽ lên bản sao của mình, còn `anh_chung` mới vẽ cả ba.
- **Bài học:** một video so sánh nói được những thứ bảng số không nói được. Bảng ghi
  "CNN trung vị 0,133 m" không cho biết CNN không bao giờ tự nhận là mình sai; phải
  nhìn cột đếm đứng im suốt 60 giây mới thấy.

---

## 28/12 — Video xuất ra bị giật, và cái bẫy codec

- **Vấn đề:** `so_sanh_3_model.py` xuất video giật. Nguyên nhân: script ghi **một khung
  hình cho mỗi lần đoán**, mà model chỉ đoán 5 lần/giây, nên video ra đúng 5 fps.
- **Các lựa chọn:** (a) bắt model đoán 30 lần/giây — tốn gấp 6 lần thời gian, vô nghĩa vì
  heatmap không cần dày đến thế; (b) giữ 5 lần đoán nhưng **ghi 30 khung/giây**, giữa hai
  lần đoán cho chấm trượt dần từ điểm cũ sang điểm mới.
- **Chọn gì, vì sao:** chọn (b). `chay_video.py` của Nam Phong đã làm đúng cách này từ
  trước, tôi chỉ quên mang sang. Đo lại: chấm di chuyển 0,3–1,3 pixel mỗi khung, đều, không
  còn nhảy cóc.
- **Kết quả, và cái bẫy:** ghi 30 fps là gấp 6 lần số khung, nên tôi đổi sang codec `avc1`
  (H.264) cho nhẹ. File **phình từ 7,4 MB lên 234 MB** cho cùng một video 60 giây.

  Nguyên nhân: máy thiếu thư viện `openh264-2.5.0-win64.dll`. OpenCV **vẫn mở
  VideoWriter thành công**, không báo lỗi, chỉ in một dòng cảnh báo lẫn giữa các dòng khác,
  rồi ghi ra file gần như không nén — 133 KB mỗi khung thay vì 6,8 KB.

  | Codec | Dung lượng, video 60 giây 30 fps |
  | :--- | ---: |
  | `avc1` (thiếu thư viện) | 234 MB |
  | **`mp4v`** | **12 MB** |

  Quay lại `mp4v`, thêm tham số chọn fps.
- **Sai ở đâu, sửa thế nào:** tôi thử codec bằng **ảnh nhiễu ngẫu nhiên**. Nhiễu thì không
  nén được bằng cách nào cũng vậy, nên `avc1` chỉ hơn `mp4v` 17% và tôi tưởng nó ổn. Video
  thật có các khung giống nhau liên tiếp, đó mới là chỗ codec thể hiện — và là chỗ `avc1`
  hỏng hoàn toàn. Phải thử bằng dữ liệu thật.
- **Bài học:** một thư viện thiếu không phải lúc nào cũng làm chương trình dừng; có khi nó
  chỉ làm kết quả tệ đi âm thầm. Và khi đo một thứ, phải đo bằng **dữ liệu giống thật**,
  không phải dữ liệu ngẫu nhiên cho tiện.

  Cũng ghi lại hai ước tính sai của tôi để lần sau dè dặt hơn: tôi đoán `test3.mp4` chạy
  15–17 phút, thực tế **20,7 phút**; đoán file nặng 200 MB, thực tế **459 MB**. Cả hai đều
  do suy ra từ video 576×576 rồi áp cho video 1280×720.
