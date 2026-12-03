# Model card – Document Classification System

## Mục đích

Demo nghiên cứu đa nhãn cho tài liệu tài chính tiếng Anh. Trả các topic trong schema 90 nhãn, nhóm cha dẫn xuất, queue và quyết định review. Không dùng cho quyết định ảnh hưởng quyền lợi cá nhân hoặc khẳng định hỗ trợ mọi loại email.

## Các phiên bản

Baseline: TF-IDF word unigram/bigram và one-vs-rest Logistic Regression. Ngưỡng dự đoán chọn từ validation với fallback khi nhãn thiếu mẫu. Parent closure là quy tắc nghiệp vụ.

Transformer: BERT tiền huấn luyện được fine-tune với đầu ra nhãn gốc, nhóm cha và loss nhất quán tùy cấu hình. Kết quả chỉ được xem là có khi notebook/CLI thực sự chạy và lưu artifact. BERT head ngẫu nhiên chưa train không được đưa vào phục vụ như một mô hình đã học.

Artifact `bert-tiny-v2` dùng `google/bert_uncased_L-2_H-128_A-2`, được huấn luyện 8 epochs trên CPU. Official test đã được đánh giá một lần: leaf micro-F1 0.8643, macro-F1 0.5037; chi tiết và giới hạn so sánh ở `reports/RESULTS.md`. BERT-base có notebook Colab nhưng chưa có kết quả chạy.

## Đánh giá

Các phép đo thực tế được lưu trong `reports/RESULTS.md` và các tệp JSON đi kèm. Mọi con số thuộc version, split và hardware cụ thể. Leaf quality không đồng nhất với chất lượng trên nhóm tài liệu được tự động route. Chưa đo một phương diện thì ghi chưa đo.

## Explainability và sai lệch

Linear feature contribution giải thích score baseline theo nhãn. LIME/SHAP là đường giải thích bổ sung khi được cài/chạy. Không gọi attribution là nguyên nhân trong thế giới thực. Với Transformer, cần phương pháp phù hợp riêng.

So sánh tần suất nhãn, độ dài và nhóm chủ đề để phát hiện chênh lệch hiệu năng. Đây chưa phải đo fairness nhân khẩu. Không có thuộc tính protected group đáng tin cậy trong benchmark để tự kết luận hệ thống công bằng.

## Giới hạn

Nhãn cực hiếm có thể không có mẫu validation và không nhận được threshold riêng. Centroid OOD gate có thể từ chối nhầm ID và chấp nhận nhầm OOD; cần báo các tỷ lệ này. Thêm nhãn mới đòi hỏi schema và training mới. Replay supervised updates không đồng nghĩa khả năng continual learning không quên đã được chứng minh. Không bảo đảm encoder chưa gặp dữ liệu công khai khi pretrain.

## Vận hành

Bundle gắn với version, taxonomy và dữ liệu. Readiness phụ thuộc load bundle thành công. Chỉ thay active pointer sau gate; giữ model cũ để rollback. Không lấy nhãn dự đoán làm ground truth hoặc dùng final test để retrain.
