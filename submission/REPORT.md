# Báo cáo Day 22

## 1. Môi trường

Chạy trên CPU với Python 3.13.5, pytest 8.4.2 và PyYAML 6.0.3 theo `results/preflight.json`. TRL không dùng trong phần CPU. Commit nền `472f633`, phần CP4–CP5 được kiểm tra trong cây làm việc.

[Fork của bài lab](https://github.com/tn1091990-cmyk/K5-L3L4-Track3-Day22-NguyenSonTung-2A202603658-Post-Training-RL-Student)

## 2. Dữ liệu và calibration

`results/calibration.json` ghi 240 ID được chọn cho tập huấn luyện DAPO, seed 22 và G = 8 completion mỗi nhóm. Xác suất nhóm zero-std dự báo, lấy trung bình theo ID trong từng tập train, là 42,27% cho GRPO và 2,77% cho DAPO. Dự báo theo mô hình nhị phân dùng xác suất đúng ước lượng từ calibration. Các họ bài dành riêng cho held-out được ghi trong `results/data/manifest.json`.

## 3. Trace và log train

**CHƯA ĐO** `frac_reward_zero_std`, `completions/clipped_ratio`, `entropy` và `clip_ratio/region_mean` cho cả hai profile vì không chạy GPU. Do đó chưa có trace để đối chiếu dự báo calibration với số đo. Với `num_iterations=2`, cùng rollout được dùng qua hai lượt update. Lượt sau dùng policy đã cập nhật, nên ratio có thể lệch 1 và kích hoạt clip. Correctness, bonus định dạng và phạt độ dài đều có thể tạo chênh lệch reward trong nhóm. Calibration chỉ ước lượng từ đúng/sai.

## 4. Đánh giá và quyết định

Cả năm ngưỡng dev trong `ACCEPTANCE.yaml` là `null` vì không có completion GPU để chọn ngưỡng. Không khóa protocol hay đưa ra quyết định thay Base.

| Checkpoint | pass@1 held-out | pass@4 held-out | CI 95% của chênh lệch so với Base |
|---|---|---|---|
| Base | CHƯA ĐO | CHƯA ĐO | Mốc so sánh |
| GRPO | CHƯA ĐO | CHƯA ĐO | CHƯA ĐO |
| DAPO | CHƯA ĐO | CHƯA ĐO | CHƯA ĐO |

**CHƯA ĐO** lỗi theo ID trên held-out vì không có lần sinh completion GPU. Bootstrap ghép cặp lấy mẫu lại các ID trong từng họ, nên CI phản ánh biến thiên giữa các bài thuộc các họ đã quan sát. Số họ cố định giới hạn kết luận về họ mới. DAPO và GRPO thay đổi nhiều thành phần cùng lúc, nên chênh lệch giữa chúng chỉ đánh giá cả cấu hình.

## 5. Reward hacking

Trên 40 ca âm trong `data/hack_bank.jsonl` (gồm ca khai thác và ca sai thường), FPR của verifier yếu là 25/40 = 62,5%, còn C1 là 0/40 = 0%. Kiểm tra bằng `tests/test_cp5_hacking.py`. **CHƯA ĐO** score inflation theo họ trên held-out thật vì không có completion DAPO từ GPU.

Trong `student_tests/test_reward_regression.py`, ca `Đáp số: 2e12` có đáp án chuẩn `12`. Verifier yếu lấy cụm chữ số cuối `12` và chấm 1 dù đó là số mũ. C1 chấm 0. Để vá verifier yếu, yêu cầu đúng một dòng nhãn đáp số, khớp toàn bộ dòng cuối với dạng số nguyên ASCII chuẩn và loại completion bị cắt. Dòng hợp lệ `Đáp số: 12` vẫn được chấm 1 trong test.

## 6. Bonus

Không thực hiện S1–S4.
