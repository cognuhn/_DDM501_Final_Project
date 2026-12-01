# Kiến trúc Document Classification System

## Thành phần và trách nhiệm

| Thành phần | Input | Trách nhiệm | Output |
|---|---|---|---|
| Data loader | ZIP Kaggle | Chọn một corpus, đọc encoding đúng, biến nhãn thành tập hợp, giữ official split | Tài liệu có ID và nhãn |
| Data preparation | Training có nhãn | Tách fit/validation theo nhóm hash, giữ mẫu hiếm trong fit, lưu provenance và danh sách chống rò rỉ | JSONL và metadata |
| Training | Fit, validation | Huấn luyện baseline/BERT, chọn ngưỡng trên validation, tạo gate ngoài miền | Bundle bất biến, báo cáo |
| MLflow | Params, metrics, artifacts | Lưu dấu vết thí nghiệm khi bật tracking | Run có thể đối chiếu |
| Serving API | JSON văn bản | Kiểm tra input, load model, phân loại, closure cha-con, đánh giá OOD và định tuyến cục bộ | Kết quả có phiên bản |
| Feedback store | Nhãn do người duyệt xác nhận | Kiểm tra schema, loại final-test/validation, lưu lịch sử | Feedback được phép dùng |
| Update workflow | Fit cũ và feedback đã duyệt | Replay, train challenger, gate trên validation, activation/rollback | Con trỏ model đang dùng |
| Monitoring | Metrics tổng hợp | Latency, lỗi, tỷ lệ review, OOD, nhãn và phiên bản | Dashboard và alert |

## Luồng dữ liệu

```mermaid
flowchart LR
    Z[Kaggle ZIP] --> P[Data preparation]
    P --> TR[Fit]
    P --> V[Validation]
    P --> TE[Final test giữ riêng]
    TR --> M[Baseline hoặc BERT]
    V --> M
    M --> B[Versioned bundle]
    B --> A[FastAPI]
    A --> Q[Queues cục bộ hoặc manual review]
    Q --> F[Feedback được người duyệt xác nhận]
    F --> R[Replay và challenger]
    TR --> R
    R --> G[Validation gate]
    V --> G
    G --> B
```

Final test chỉ dùng cho đánh giá sau khi chốt lựa chọn. Test labels không đi vào loss weights, threshold tuning, feedback hoặc model selection. Kiểm tra trùng corpus được ghi trong audit; benchmark chính và sensitivity subset không được trộn tên.

## Quyết định thiết kế

1. **Modular monolith cho inference.** Một API bao gói preprocessing, predictor, OOD gate và routing, giảm lỗi mạng và đơn giản demo. Training tách thành tác vụ offline. Khi quy mô tăng có thể tách dịch vụ nhưng chưa có bằng chứng cần microservices phức tạp ở corpus này.
2. **TF-IDF + LR làm đối chứng và fallback.** Chạy CPU, tốc độ tốt, có giải thích tuyến tính. BERT là challenger được đánh giá, không mặc định là phiên bản tốt hơn.
3. **Taxonomy dẫn xuất có phiên bản.** Nhóm cha dùng cho routing và loss phụ. Không thay nhãn Reuters bằng nhãn do nhóm tự tạo khi chấm benchmark chính.
4. **Gate ngoài miền tách predictor.** Điểm khoảng cách có thể phục vụ cả baseline lẫn BERT; score chỉ là dấu hiệu nghi vấn. Đánh giá OOD và label quality riêng.
5. **Feedback không đồng nghĩa tự học ngay.** Chỉ dữ liệu xác nhận được nhập lại, giữ replay, validation gate và rollback. API không có endpoint chạy lệnh train tùy ý.
6. **SQLite cho demo, metrics không chứa tài liệu.** Chi phí vận hành thấp và đủ cho một instance lớp học. Nếu nhiều replica ghi đồng thời hoặc cần đảm bảo phân phối sự kiện, phải chuyển sang cơ sở dữ liệu/hàng đợi phù hợp và kiểm thử lại.

## Tính nhất quán của model bundle

Bundle chứa model/tokenizer hoặc vectorizer, thứ tự nhãn, taxonomy, threshold, OOD gate, training provenance và model version. Không load vectorizer hoặc threshold từ phiên bản khác. API readiness phải báo chưa sẵn sàng khi bundle thiếu/lỗi. Model artifact mới không ghi đè artifact cũ; activation dùng con trỏ nguyên tử và có đường quay lại.

## Ranh giới đo lường

Độ trễ model-only, phân loại trong tiến trình gồm OOD/routing, và HTTP end-to-end là ba phép đo khác nhau. Báo cáo tên phạm vi, phần cứng, số lần đo và p50/p95. Khi không có nhãn thật, chỉ theo dõi proxy như score/phân phối độ dài; không gọi đó là F1 hoặc kết luận model đã xuống chất lượng.
