# Kết quả thực nghiệm và trạng thái kiểm chứng

Baseline, OOD, feedback và latency bên dưới lấy từ lần chạy thực tế ngày 15/11/2026. Ngày 19/11/2026, BERT-tiny đã được đánh giá một lần trên official test từ artifact huấn luyện có sẵn; kết quả mới và cấu hình được ghi riêng bên dưới. BERT-base GPU vẫn chưa chạy.

## Dữ liệu và cấu hình đã chạy

- Split: fit 6215, validation 1554, final test 3019. Giữ đủ 90 nhãn trong fit.
- 7 nhãn không có mẫu validation; 37 nhãn dùng threshold fallback vì chưa đủ 5 mẫu validation dương.
- Baseline C=4, TF-IDF unigram/bigram, tối đa 40.000 đặc trưng; seed 42. Tham số này được quy định trước khi mở final test.
- Phương pháp support-aware threshold đã được quy định trước, threshold thực tế chọn chỉ từ validation. Không chọn phương pháp bằng kết quả test.
- Có đường tuning fit-only repeated group holdout trong mã, nhưng chưa dùng để chọn lại baseline sau khi đã mở test. Nếu chạy một nghiên cứu tuning mới, phải công bố protocol riêng và tránh chọn theo test.
- Thời gian khối huấn luyện/threshold/OOD theo bộ đếm hiện tại: 15.23 giây; bộ đếm chưa gồm bước vectorizer.fit_transform trước đó. Không gọi đây là tổng thời gian pipeline.

## Validation và ảnh hưởng ngưỡng

| Cùng một model baseline | Micro-F1 | Macro-F1 trên 90 nhãn | Exact-set accuracy |
|---|---:|---:|---:|
| Ngưỡng cố định 0,5 | 68.29% | 13.24% | 63.00% |
| Ngưỡng global chọn trên validation | 79.46% | 28.07% | 68.21% |
| Ngưỡng theo nhãn có fallback | 83.08% | 33.52% | 74.77% |

Đây là các kết quả validation dùng hiệu chỉnh, không phải ba lần kiểm chứng độc lập ngoài mẫu. Bảng cho thấy threshold là một phần quan trọng của hệ thống đa nhãn, chưa chứng minh BERT hoặc hierarchy đã cải thiện.

## Final test chính thức của baseline đã cố định

| Chỉ số | Giá trị |
|---|---:|
| Micro-F1 | 84.47% |
| Macro-F1, đủ 90 nhãn, zero_division=0 | 36.32% |
| Samples-F1 | 86.81% |
| Exact-set accuracy | 76.98% |
| Hamming loss | 0.004255 |

Kết quả này đo tập nhãn thô trước OOD gating và routing; chưa phải độ chính xác của các tài liệu được tự động chuyển. Thống kê accepted-only/coverage cần báo riêng khi đánh giá chính sách định tuyến.

| Nhóm nhãn theo số mẫu fit | Số nhãn | Macro-F1 trong nhóm |
|---|---:|---:|
| Hiếm: dưới 20 | 52 | 10.26% |
| Vừa: từ 20 đến dưới 100 | 27 | 66.91% |
| Phổ biến: ít nhất 100 | 11 | 84.41% |

## Transformer BERT-tiny trên official test

Artifact `bert-tiny-v2` được huấn luyện trên CPU với `google/bert_uncased_L-2_H-128_A-2`, 8 epochs, batch 32, max length 128, seed 42 và learning rate 0.0003. Ngưỡng được chọn từ validation; `min_support=10000` khiến tất cả 90 nhãn dùng ngưỡng global. Ngày 19/11/2026 chạy evaluation official test một lần, không điều chỉnh mô hình theo kết quả này. Bằng chứng chi tiết ở [bert_tiny_v2_test.json](bert_tiny_v2_test.json).

| Chỉ số test | Giá trị |
|---|---:|
| Micro-F1 | 86.43% |
| Macro-F1 trên 90 nhãn | 50.37% |
| Samples-F1 | 90.00% |
| Exact-set accuracy | 82.91% |
| Hamming loss | 0.003706 |
| Derived parent micro-F1 | 95.27% |

Macro-F1 theo support fit: rare (<20) 29.93% trên 52 nhãn; medium (20–99) 76.19% trên 27 nhãn; frequent (≥100) 83.63% trên 11 nhãn. Parent score được suy ra bằng taxonomy closure từ các nhãn lá dự đoán, không phải phép đo head cha phụ trợ.

Không kết luận BERT đã cải thiện baseline chỉ từ hai bộ số này: baseline dùng threshold per-label support-aware, còn BERT-tiny dùng threshold global cho mọi nhãn; cấu hình huấn luyện cũng khác. Chưa chạy ablation hierarchy hoặc BERT-base GPU.

Nhận xét: micro-F1 tương đối tốt nhưng hiệu quả trên nhãn hiếm còn thấp. Đây là điểm yếu đo được của baseline, làm cơ sở cho thí nghiệm Transformer/loss cân bằng; chưa được xem là đã giải quyết xong nhãn hiếm.

Phân tích nhạy cảm loại 6 mẫu test trùng nội dung training sau chuẩn hóa, còn 3013 mẫu: micro-F1 84.49%. Đây là subset chẩn đoán, không đổi tên thành official test.

Parent micro-F1 sau suy nhóm cha từ nhãn con: 93.38%. Vì nhóm cha là taxonomy dẫn xuất và không gian nhãn dễ hơn, không so trực tiếp con số này với leaf-F1 để kết luận mô hình tốt hơn. Baseline closure bảo đảm nhất quán theo cấu hình; chưa chứng minh tác dụng học hierarchy của BERT.

## Phép thử phát hiện topic chưa biết

Chỉ dùng official training để dựng thí nghiệm. Topic proxy: cocoa, coffee. Topic chưa biết để test: rubber, ship. Topic sets không giao nhau. Tài liệu mixed bị loại khỏi known fitting và báo riêng. Gate hiệu chỉnh bằng ngân sách từ chối nhầm ID 5%; proxy là chẩn đoán phát triển, không dùng nhãn official test.

Số mẫu: known-fit 5169, ID calibration 1107, ID test 1108, unseen-topic test 139.

| Chỉ số unseen-topic test | Giá trị |
|---|---:|
| AUROC | 0.8858 |
| AUPR, OOD là lớp dương | 0.3863 |
| Từ chối nhầm ID tại gate | 4.42% |
| Recall OOD tại gate | 33.09% |
| FPR tại OOD TPR 95% | 35.11% |
| Tỷ lệ từ chối tài liệu mixed | 13.76% |

Nhận xét: điểm số có khả năng phân biệt trong mô phỏng, nhưng ngưỡng bảo vệ ID làm bỏ sót nhiều unknown-topic. Không diễn giải AUROC thành accuracy, không gọi recall khoảng một phần ba là đã phát hiện tốt mọi OOD. Cần đánh giá thêm trên dữ liệu miền ngoài thật và cân nhắc đánh đổi theo mục tiêu nghiệp vụ.

## Giải thích dự đoán

Đã chạy LIME 500 nhiễu trên một câu tài chính tổng hợp do phiên kiểm chứng tạo, nhãn earn. R² của surrogate cục bộ: 0.8297. Đây là độ khớp cục bộ, không phải accuracy mô hình hoặc chứng minh nhân quả.

Các feature nổi bật gồm earnings, profit và quarterly. Bằng chứng riêng trong explanation_verification.json. Không suy rộng từ một ví dụ sang độ tin cậy của mọi lời giải thích.

## Kiểm chứng cập nhật liên tục

Đã chạy export một feedback tổng hợp phục vụ kiểm tra luồng, train challenger trên toàn bộ fit cũ cùng ví dụ đó, rồi gate trên validation giữ riêng khỏi train/feedback. Đây không phải phản hồi người dùng thật và không chứng minh lợi ích học từ tương tác thực tế.

- Incumbent macro-F1: 0.335235; challenger: 0.335154.
- Gate passed: False. Macro-F1 giảm nhẹ nên activation bị chặn; không thay mô hình đang dùng.
- Unit/integration tests kiểm tra cả đường gate thành công, activation và rollback trên dữ liệu kiểm thử nhỏ. Kết quả lần chạy toàn corpus nêu trên là đường bị chặn, không ghi thành một lần promotion thành công.
- Validation đã dùng chọn threshold, nên đây là gate vận hành trên validation giữ riêng khỏi feedback; không gọi nó là một tập kiểm chứng thống kê chưa từng dùng cho model selection. Muốn ước lượng tác động nhiều vòng cập nhật cần thêm temporal/final audit set và protocol riêng.

## Độ trễ CPU

Đo 100 tài liệu trong validation sau một lần warm-up. Phạm vi: in-process single-document classification including OOD and routing, excluding HTTP. P50 21.40 ms; P95 23.62 ms.
Môi trường: Windows-11-10.0.26300-SP0; Intel64 Family 6 Model 165 Stepping 2, GenuineIntel; Python 3.12.14. Đây chưa phải HTTP load test hoặc cam kết SLA; tác vụ cùng máy có thể ảnh hưởng số đo.

## Tracking và trạng thái còn lại

- MLflow file tracking đã chạy thực tế: 1 run; thông tin trong mlflow_run_verification.json. Run logs giữ tại môi trường làm việc, không đóng gói bản sao model lần nữa.
- Kiểm thử, lint, kiểm tra notebook/cấu hình và giới hạn build: xem [docs/VERIFICATION.md](../docs/VERIFICATION.md).
- BERT-tiny: huấn luyện CPU và official test đã chạy; chưa có lần train/evaluate trên GPU. BERT-base Colab có notebook, nhưng cần chạy trong Colab. Ablation T0/T1/T2 và so sánh trên protocol đồng nhất còn thiếu.
- Docker Engine/Compose: chưa chạy trong môi trường này. Cấu hình có sẵn nhưng chưa chứng minh service health/dashboard/alert hoạt động thật.
- GitHub Actions/deploy từ xa: có workflow, chưa tạo/push repo hoặc chạy từ xa. Nhóm cần chạy và giữ bằng chứng trước khi nộp.
- Khảo sát 18 bài là danh mục sàng lọc với nguồn; việc đọc sâu và ghi phiếu toàn văn của toàn bộ danh mục vẫn cần hoàn thiện.

![Kết quả validation và chênh lệch theo tần suất nhãn](results_overview.png)
