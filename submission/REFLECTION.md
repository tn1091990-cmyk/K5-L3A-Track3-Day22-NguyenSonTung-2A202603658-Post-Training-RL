# Phản tư (reflection) Day 22

1. Với tám mẫu Bernoulli độc lập và cùng xác suất đúng 0,95, xác suất cả nhóm đúng hoặc cả nhóm sai là 0,95⁸ + 0,05⁸ ≈ 0,66342, tức 66,34% nhóm. Nếu cả nhóm đồng reward thì advantage bằng 0. Với β = 0, gradient từ nhóm đó bằng 0. **CHƯA ĐO** tỷ lệ nhóm đồng reward thực tế vì không có log GPU.
2. Tính P(đúng ∣ đạt C1) bằng số completion đạt định dạng C1 và có đáp số đúng chia cho tổng completion đạt định dạng C1, trên cùng tập mẫu của mỗi checkpoint. So sánh tỷ lệ này cùng tỷ lệ đạt định dạng để xem phần cải thiện đến từ đâu. **CHƯA ĐO** vì không có completion từ run GPU.
3. pass@1 đo cơ hội đúng khi lấy một mẫu. pass@4 đo cơ hội có ít nhất một lần đúng trong bốn mẫu. Một checkpoint có thể đạt pass@1 cao nhờ giải chắc một nhóm bài, trong khi checkpoint khác thường có ít nhất một lời giải đúng trên nhiều bài hơn. Entropy có thể phản ánh độ đa dạng khi lấy mẫu, nhưng mẫu đa dạng cũng có thể sai. **CHƯA ĐO** xếp hạng và entropy vì không chạy GPU.
4. **CHƯA ĐO** CI DAPO − GRPO vì không có run GPU. Với delta ghép cặp D theo bài, SE xấp xỉ SD(D)/√n nếu các bài độc lập. Giả sử hai chỉ báo đúng gần Bernoulli(0,5), độc lập trong mỗi cặp để minh họa, Var(D) ≈ 0,5 và SE với 200 bài là 0,05, tức 5 điểm phần trăm. Với kiểm định hai phía ở mức 5% và power 80%, phát hiện chênh lệch 0,03 cần khoảng (1,96 + 0,84)² × 0,5 / 0,03² ≈ 4.356 bài. Tương quan ghép cặp và cấu trúc họ sẽ thay đổi cỡ mẫu cần thiết.
5. So sánh hiện tại chỉ ước lượng hiệu quả của cả cấu hình. Để đo riêng Clip-Higher, giữ seed, model gốc, dữ liệu train, mask, reward, loss và ngân sách rollout như nhau rồi chỉ đổi cận clip trên. So sánh pass@1 và CI ghép cặp trên cùng dev.
6. Theo dõi chênh lệch pass@1 giữa verifier yếu và C1 trên cùng completion, FPR trên tập ca âm, tỷ lệ đạt định dạng và accuracy C1 trên dev. Nếu reward train tăng nhưng accuracy C1 đi ngang trong khi chênh lệch điểm tăng, policy có thể đang tận dụng cách verifier lấy số cuối.
7. RLVR phù hợp với bài tính tồn kho có đáp số xác minh tự động. SFT phù hợp để dạy mẫu phản hồi chuẩn khi có cặp yêu cầu và câu trả lời chất lượng. DPO phù hợp cho bài như viết email hỗ trợ, khi có thể thu cặp phản hồi được người đánh giá ưu tiên và ít ưu tiên hơn.

## Khai báo AI

Dùng OpenAI Codex để đọc đề, triển khai code CP4–CP5, thêm ca hồi quy, và soạn báo cáo cùng phản tư. Đối chiếu bằng pytest, các lệnh check của repo, dữ liệu calibration và ngân hàng ca âm. Các kết quả cần GPU được ghi CHƯA ĐO.
