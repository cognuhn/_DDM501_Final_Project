# Checklist hoàn thiện và nộp DDM501

## Báo cáo và thực nghiệm

- [x] Tên đề tài, business context, use cases, phạm vi và targets rõ.
- [ ] Related Works có 15–20 bài đã đọc sâu, trích dẫn và phân biệt phát biểu tác giả/suy luận của nhóm.
- [x] Ghi đúng nguồn Reuters, 90 nhãn, official split, nested copies, nhãn hiếm và duplicate audit.
- [x] Mô tả taxonomy do nhóm xây, loss đa nhãn/phân cấp, OOD protocol và feedback loop.
- [x] Có baseline và BERT-tiny với tham số, seed, hardware và kết quả thực tế; ablation còn thiếu.
- [x] OOD đo riêng, mixed documents được xử lý và không gọi simulated OOD là mọi miền ngoài.
- [x] Continuous learning có bằng chứng export/retrain/gate/activation/rollback và kiểm tra chống rò rỉ.
- [x] Responsible AI có giải thích mô hình, slice analysis, privacy và giới hạn.
- [x] Kết luận chỉ ghi đóng góp đã có bằng chứng.

## Repository và hệ thống

- [ ] Nhóm tạo GitHub repo public hoặc thêm giảng viên làm collaborator.
- [ ] Mỗi thành viên có commit và vai trò thật; cập nhật CONTRIBUTING.
- [ ] README và CLI chạy được trên một máy mới.
- [x] Có README, ARCHITECTURE, CONTRIBUTING, requirements, Dockerfile, docker-compose và workflows.
- [x] Có giao diện demo trong API cho phân loại, kết quả định tuyến và gửi feedback người duyệt.
- [x] Unit/integration/data/model tests: 36 tests passed; coverage báo cáo trước UI là 81%.
- [ ] CI chạy thật; Docker build và Compose health checks chạy thật.
- [x] MLflow có một run thật; Prometheus scrape, Grafana dashboard và alert chưa kiểm chứng.
- [x] Gói dự án không chứa Reuters thô, credentials, môi trường ảo hoặc caches.

## Thuyết trình

- [ ] 15–20 phút nội dung, 10 phút Q&A, mọi thành viên tham gia demo/giải thích.
- [ ] Demo đa nhãn, hierarchy, review/OOD, explainability và vòng cập nhật model.
- [x] Có phương án chạy CPU khi GPU/Internet không có: baseline và BERT-tiny.
- [ ] Mỗi người trả lời được phần đóng góp và các quyết định kiến trúc.
- [ ] Không sửa ảnh chụp kết quả hoặc điền số giả cho thí nghiệm chưa chạy.

Checklist này là công cụ theo dõi. Những mục chưa có bằng chứng vẫn để trống, không tự đánh dấu vì mã/cấu hình đã tồn tại.
