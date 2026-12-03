# Báo cáo Bonus — Lab Ngày 19 (Data-Centric AI)

## 1. So sánh Mô hình C (`D19-v1 + đêm giả`) với A và B trên tập test niêm phong

### Thiết lập thí nghiệm
- **Mô hình A (`D19-v1`):** Bản dữ liệu sạch sau Phần 2–3 (693 khung, 0 phiên chồng tập, 0 lỗi hình học).
- **Mô hình B (`D19-v2`):** `D19-v1` + **60 khung ảnh thật** chọn từ `pool` theo chính sách K (phủ 19 phiên, gồm 22 khung thuộc 8 phiên tối độc lập, tốn 60/60 suất gán nhãn).
- **Mô hình C (`D19-v1 + đêm giả`):** `D19-v1` + **60 khung ban ngày** lấy từ `TAP_V1["train"]` và biến đổi bằng `lam_toi(gamma=2.2, he_so=0.45, nhieu=6.0)` (nguồn `aug`, có khung cha, tốn **0 suất**).
- Cả 3 mô hình dùng cùng kiến trúc `yolo26n.pt`, 15 epoch, `imgsz=640`, `batch=16`, `seed=0` trên Tesla T4 và đo trên cùng tập test niêm phong (`TEST_SHA = 85e9b4cdf96ce75e...`, lát tối gồm 42 khung, 847 người, 10 phiên).

### Kết quả thực nghiệm

| Mô hình | Dữ liệu bổ sung | Suất gán nhãn | `mAP50_tat_ca` | `mAP50_toi` | `recall_toi` | `recall_nguoi_toi` |
|---|---|---:|---:|---:|---:|---:|
| **A · D19-v1** | Không | 0 | 0.291 | 0.281 | 0.331 | 0.288 |
| **B · D19-v2** | 60 khung thật (`pool`, chính sách K) | 60 | **0.299** | **0.298** | **0.343** | 0.270 |
| **C · v1 + đêm giả** | 60 khung ngày qua `lam_toi()` | 0 | 0.294 | 0.276 | 0.335 | 0.285 |

### Phân tích: Vì sao "đêm giả" không thay được đêm thật?
- Trên lát cắt tối, **C (`mAP50_toi = 0.276`) thấp hơn cả A (`0.281`, giảm `-0.005`) và kém xa B (`0.298`, thấp hơn `-0.022`)**. Tương tự, `recall_nguoi_toi` của C (`0.285`) cũng không cải thiện so với A (`0.288`), và `recall_toi` chung của C (`0.335`) chỉ tăng nhẹ `+0.004` trong khi B tăng `+0.012` (`0.343`).
- Nguyên nhân gốc nằm ở khoảng cách vật lý giữa biến đổi điểm ảnh toàn cục và điều kiện ghi hình ban đêm thực tế:
  1. `lam_toi()` chỉ kéo tối đều toàn ảnh theo hàm mũ gamma (`^2.2 * 0.45`), ám xanh kênh B và cộng nhiễu Gaussian độc lập. Cấu trúc chiếu sáng ban ngày (ánh sáng phân tán đều, bóng đổ mềm) vẫn giữ nguyên.
  2. Ảnh đêm thật từ drone VisDrone có **độ tương phản cục bộ cực mạnh**: nguồn sáng điểm (đèn đường, đèn pha xe, biển hiệu) tạo vùng cháy sáng cục bộ, quầng sáng (flare/bloom), phản xạ mặt đường ướt và vùng bóng đen mất chi tiết; người đi bộ thường chỉ hiện bóng ngược sáng hoặc lọt vào vùng nửa tối với độ mờ chuyển động (motion blur) do tốc độ màn trập chậm.
  3. Ngoài ra, 60 khung "đêm giả" sinh ra từ chính các khung ban ngày đã có trong `train` (cùng góc quay, cùng bố cục giao lộ, cùng mật độ đối tượng), nên **không mang lại sự đa dạng phiên mới** như 60 khung thật từ 19 phiên mới trong `pool` của B.
- **Kết luận:** Làm tối nhân tạo chỉ hữu ích như phép tăng cường nhẹ để tránh quá khớp độ sáng trung bình, không thể thay thế dữ liệu đêm thật khi mục tiêu là cải thiện phát hiện đối tượng trong điều kiện chiếu sáng phức tạp.

---

## 2. Bài tập về nhà #1 — Tách rò rỉ khỏi khác miền (Q3)

### Mục tiêu & Thiết lập
Trong Phần 1, `M0` có `mAP50` trên `val thô` (`0.305`) gần bằng `test · tất cả` (`0.306`), dễ tạo cảm giác chia theo khung không gây sai lệch nghiêm trọng. Tuy nhiên, `M0` chịu đồng thời nhiều yếu tố nhiễu: rò rỉ phiên (58 phiên chồng tập), 10 bản trùng, nhãn lỗi ở L03/L05/L07, và sự khác biệt miền/phân bố cảnh giữa `kho` và `test`.

Để **tách riêng ảnh hưởng của rò rỉ phiên**, ta cố định toàn bộ dữ liệu sạch của `D19-v1` (**693 khung**, đã bỏ trùng, cắt biên L05, cách ly L03 và L07) và cùng cấu hình huấn luyện (`yolo26n.pt`, 15 epoch, `imgsz=640`, `batch=16`, `seed=0`), **chỉ thay đổi đơn vị chia tập**:
- **Mô hình A (`chia theo phiên`):** 542 khung train / 151 khung val, **0 phiên chồng tập**.
- **Mô hình `M_chia_khung` (`chia theo khung`):** 542 khung train / 151 khung val (ngẫu nhiên `seed=19`), tạo ra **53 phiên chồng tập** giữa train và val.

Cả hai mô hình được đo bằng cùng hàm `val` của Ultralytics (`conf=0.001, iou=0.7, imgsz=640`) trên `val_khung`, `val_phien` và `test` niêm phong (`TEST_SHA` giữ nguyên).

### Kết quả đo đạc (Tesla T4)

| Mô hình | Đơn vị chia | Phiên chồng tập | `mAP50` trên `val` riêng của mô hình | `mAP50` trên `val_phien` | `mAP50` trên `test` niêm phong | `val riêng − test` |
|---|---|---:|---:|---:|---:|---:|
| **A (`D19-v1`)** | Theo phiên | 0 | 0.2779 (`val_phien`) | 0.2779 | **0.2915** | **−0.0136** |
| **`M_chia_khung`** | Theo khung | 53 | 0.3066 (`val_khung`) | 0.2930 | 0.2870 | **+0.0196** |

### Định lượng phần đóng góp của rò rỉ và khác miền
1. **Hiệu ứng khác miền / độ khó giữa tập `kho` và `test` (khi không có rò rỉ):** Trên mô hình A (0 phiên chồng), `val_phien` (`0.2779`) thấp hơn `test` (`0.2915`) là **`-0.0136`**. Điều này cho thấy các phiên rơi vào `val_phien` có phần khó hơn trung bình tập `test` khoảng `1.36` điểm phần trăm mAP50.
2. **Hiệu ứng lạc quan ảo do rò rỉ phiên:** Khi giữ nguyên 693 khung sạch và chỉ đổi sang chia theo khung (`M_chia_khung`, 53 phiên chồng), điểm `val_khung` nhảy vọt lên `0.3066`, cao hơn `test` (`0.2870`) là **`+0.0196`**.
3. **Tách bạch bằng sai phân kép (Difference-in-Differences):**
   $$\Delta_{\text{rò rỉ}} = (0.3066 - 0.2870) - (0.2779 - 0.2915) = +0.0196 - (-0.0136) = +0.0332$$
   Riêng rò rỉ phiên đã **thổi phồng điểm đánh giá trên tập `val` thêm ~3.32 điểm phần trăm mAP50** (tương đương +11.6% tương đối so với năng lực thật trên test). Chính hiệu ứng thổi phồng `+3.32%` này đã che lấp độ khó tự nhiên giữa hai tập ở `M0` và tạo ra nghịch lý: `M_chia_khung` trông tốt hơn A tới `+0.0287` trên tập `val` riêng (`0.3066` vs `0.2779`), nhưng khi mang ra `test` niêm phong lại **kém hơn A** (`0.2870` vs `0.2915`).
