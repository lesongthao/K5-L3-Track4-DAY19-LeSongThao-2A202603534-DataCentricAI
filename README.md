# Lab Ngày 19 · Track 4 — Data-Centric AI & Data Pipelines

**Học viên:** Lê Sông Thao (`2A202603534`) · K5 Level 3 · Track 4 (Computer Vision & Data-Centric AI)  
**Bộ dữ liệu:** VisDrone2019-DET (3 lớp: `nguoi`, `xe_2_banh`, `xe_khac`, cạnh dài 960 px) · **Mô hình cố định:** `yolo26n.pt` (`ultralytics==8.4.171`, 15 epoch, `imgsz=640`, `batch=16`, `seed=0`, GPU Tesla T4)

---

## Quy trình Data-Centric AI

```mermaid
flowchart LR
    Raw["D19-thô (58 phiên chồng, lỗi nhãn)"] --> Audit["Kiểm toán SHA-256 & dHash (Bỏ 10 trùng)"]
    Audit --> Split["Chia tầng theo phiên (0 phiên chồng)"]
    Split --> Clean["Cắt biên L05 (400 hộp) & Cách ly L03, L07"]
    Clean --> V1["D19-v1 (637 train / 180 val)"]
    V1 --> Pool["Chính sách K: +60 khung pool (19 phiên, 8 tối)"]
    Pool --> V2["D19-v2 & Manifest SHA (7233b27c029493a4)"]
    V2 --> Eval["Đo Test niêm phong (234 khung / 24 phiên)"]

    classDef raw fill:#eff6ff,stroke:#2563eb,color:#1e3a8a,stroke-width:1.5px;
    classDef proc fill:#f5f3ff,stroke:#7c3aed,color:#4c1d95,stroke-width:1.5px;
    classDef out fill:#ecfdf5,stroke:#059669,color:#064e3b,stroke-width:1.5px;
    class Raw,Audit,Split raw;
    class Clean,V1,Pool proc;
    class V2,Eval out;
```

---

## Tóm tắt kết quả trên tập test niêm phong

`TEST_SHA`: `85e9b4cdf96ce75e9e0e6f5239948e64212eb5ab91a491a5a683ef5fd8235e60` (234 khung / 24 phiên; lát tối `do_sang < 70`: 42 khung, 847 người, 10 phiên có người).

| Mô hình | Phiên bản dữ liệu | `mAP50_tat_ca` | `mAP50_sang` | `mAP50_toi` | `recall_toi` | `recall_nguoi_toi` | CI 95% `recall_nguoi_toi` |
|---|---|---:|---:|---:|---:|---:|---|
| **M0 (nhóm trước)** | D19-thô (chia theo khung, 58 phiên chồng, nhãn lỗi) | 0.306 | 0.305 | 0.303 | 0.325 | 0.246 | — |
| **A · D19-v1** | Bỏ 10 bản trùng, chia lại theo phiên (0 chồng), cắt biên L05, cách ly L03 & L07 | 0.291 | 0.295 | 0.281 | 0.331 | **0.288** | 0.16–0.40 |
| **B · D19-v2** | `D19-v1` + 60 khung thật từ `pool` (chính sách K: 19 phiên, 8 phiên tối, 5 khung `None`) | **0.299** | **0.301** | **0.298** | **0.343** | 0.270 | 0.15–0.36 |
| **C · v1 + đêm giả** *(Bonus)* | `D19-v1` + 60 khung ngày biến đổi qua `lam_toi()` (`aug`, 0 suất) | 0.294 | — | 0.276 | 0.335 | 0.285 | — |

### Đối chiếu giao thức đã khóa (`TIEU_CHI_DAT`)
- `khoa_luc`: `2026-12-03T06:59:28.356611+00:00` (trước thời điểm train A `06:59:29.042858+00:00`).
- **Ngưỡng bảo vệ (`mAP50_giam_toi_da <= 0.01`):** B đạt `0.299` vs A `0.291` (tăng `+0.008`) → **Đạt**.
- **Ngưỡng mục tiêu (`recall_nguoi_toi_tang_it_nhat >= 0.02`):** B đạt `0.270` vs A `0.288` (chênh `-0.018`) → **Chưa đạt**. Khoảng tin cậy 95% bootstrap theo phiên rộng và chồng lấn nặng (`[0.16, 0.40]` vs `[0.15, 0.36]`) do lát tối test chỉ có 10 phiên có người và tập trung vào `P9953` (14 khung), `P9948` (8 khung).

---

## Các quyết định xử lý dữ liệu chính

| Hạng mục | Phát hiện | Hành động | Kết quả sau kiểm tra |
|---|---|---|---|
| **Rò rỉ & Bản trùng (Phần 2)** | 6 nhóm trùng SHA-256 + 4 cặp gần trùng dHash ≤ 4 bit (gồm phiên giả `PX001`, `PX002`); 58 phiên chồng tập | Bỏ 10 bản trùng khỏi bản dẫn xuất; chia lại phân tầng sáng/tối theo phiên (`seed=0`) | 0 bản trùng giữa tập, **0 phiên chồng tập** (637 train / 180 val) |
| **Lô L05 (Phần 3)** | 400 hộp `tran_bien` trên 140 khung | `cat_vao_anh` (0 suất) | **0 lỗi hình học** còn lại |
| **Lô L03 (Phần 3)** | 91 khung, 6.694 hộp có `0.000%` `xe_2_banh` (bị gán nhầm thành `nguoi`) | `cach_ly` (vượt ngân sách 60 suất) | Loại 91 khung khỏi train/val |
| **Lô L07 (Phần 3)** | 33 khung (2 phiên tối), cao nhất kho với `1.212` dự đoán chưa khớp/khung do bỏ sót người | `cach_ly` (giữ trọn 60 suất cho `pool`) | Loại 33 khung để tránh dạy nhãn âm giả; giữ nguyên 60/60 suất |
| **Kho `pool` (Phần 5)** | Chính sách H chỉ phủ 15 phiên, 5 phiên tối, 0 khung `bat_dinh = None` và dồn 10 khung/phiên | Chọn **chính sách K** (30% ngẫu nhiên + bất định, trần 4 khung/phiên) | Dùng 60/60 suất: phủ **19 phiên**, **22 khung thuộc 8 phiên tối**, bắt **5 khung `None`** (5 người thật bị bỏ sót) |
| **Phiên bản (Phần 7)** | Đóng gói `D19-v2` toàn bộ nguồn `goc` | Xuất `manifest_D19-v2.json` | Băm dựng lại từ đĩa khớp manifest: `7233b27c029493a4` |

---

## Tóm tắt phần Bonus (+10 điểm)

Chi tiết thí nghiệm xem tại [submission/bonus.md](submission/bonus.md):
1. **Mô hình C (`D19-v1 + đêm giả`) vs A, B:** Trên lát tối, C (`mAP50_toi = 0.276`) thấp hơn cả A (`0.281`) lẫn B (`0.298`). Phép `lam_toi()` chỉ kéo tối gamma toàn cục và ám xanh nên thiếu nguồn sáng điểm (đèn đường, đèn pha), độ tương phản ngược sáng, phản xạ mặt đường và mờ chuyển động của ảnh đêm thật.
2. **Bài tập về nhà #1 — Tách rò rỉ khỏi khác miền (Q3):** Giữ cố định 693 khung sạch `D19-v1` và đổi duy nhất cách chia từ theo phiên (**A**: 0 phiên chồng, `val 0.2779`, `test 0.2915`, `val − test = -0.0136`) sang theo khung (**M_chia_khung**: 53 phiên chồng, `val 0.3066`, `test 0.2870`, `val − test = +0.0196`) cho thấy rò rỉ phiên thổi phồng riêng điểm `val` thêm **`+0.0332 mAP50`**.

---

## Cấu trúc tệp nộp bài

```text
.
├── .gitignore
├── README.md
├── lab_day19_student.ipynb        # Notebook đã chạy sạch 51/51 cell trên GPU T4 (0 lỗi, đủ Q1–Q10)
└── submission/
    ├── ket_qua.json               # Trạng thái 10/10 gate 'ok' (0 phao), giao thức, kết quả A/B/C, Q1–Q10
    ├── manifest_D19-v2.json       # Manifest tái lập dữ liệu D19-v2 (bam_noi_dung = 7233b27c029493a4)
    └── bonus.md                   # Báo cáo mô hình C và thí nghiệm tách rò rỉ khỏi khác miền
```
