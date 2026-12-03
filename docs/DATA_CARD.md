# Data card Reuters

## Nguồn và phạm vi

[Kaggle nltkdata/reuters](https://www.kaggle.com/datasets/nltkdata/reuters), corpus Reuters-21578 ApteMod được đóng gói cho NLTK. Tiếng Anh, tin tức tài chính lịch sử. Mục tiêu học là các topic không loại trừ nhau. Không phải dữ liệu email khách hàng và không có nhãn người nhận thực tế.

Notebook Colab BERT có thể dựng một ZIP tạm từ file IDs, labels và raw text do NLTK cung cấp để chạy pipeline của repo. Hash của ZIP tạm không phải SHA-256 của ZIP Kaggle gốc; notebook ghi rõ provenance này trong metadata.

Đã kiểm tra: 10.788 ID, 90 nhãn, train 7.769, test 3.019. Cả train/test đều có đủ 90 nhãn; số lượng hỗ trợ từng nhãn rất không đều. Tệp `reports/dataset_audit.json` lưu tần suất, checksum, tài liệu đa nhãn, độ dài theo regex và kiểm tra trùng lặp.

## Chất lượng và tiền xử lý

Chọn một trong hai bản corpus lồng nhau giống hệt. Đọc ISO-8859-2 như [reader NLTK](https://www.nltk.org/_modules/nltk/corpus.html), sau đó ghi UTF-8. Nhãn trong mỗi dòng được biến thành tập hợp. Không sửa văn bản gốc trong ZIP.

Giữ nguyên official split. Nhóm hash chữ thường/khoảng trắng khi tách fit/validation. Những nhóm trùng có nhãn khác nhau vẫn giữ từng ID/nhãn; không union ground truth. Không dùng tokenizer BERT và regex word count như một đơn vị chung.

Main test giữ 3.019 mẫu để đối chiếu benchmark. Sensitivity report loại sáu mẫu test trùng với training sau chuẩn hóa; phải ghi số mẫu và không gọi sensitivity là split chính thức.

## Các loại nhãn bổ sung

Nhóm cha là taxonomy nghiệp vụ của dự án, được suy từ topic Reuters. Queue là quy tắc mô phỏng do dự án định nghĩa; không có ground truth người nhận. OOD được dựng bằng protocol giữ lại topic và phải ghi rõ là mô phỏng; corpus không có nhãn OOD sẵn. Feedback demo có nguồn khác benchmark và chỉ được dùng khi người duyệt xác nhận.

## Chống rò rỉ và phiên bản

Vectorizer, centroid, class weights và thống kê fit không dùng final-test labels. Ngưỡng chọn trên validation. Final-test và validation IDs/hashes được chặn khỏi feedback training. Mỗi model lưu hash archive, split metadata, label order, seed và taxonomy version. Dữ liệu đã công khai nên không thể bảo đảm encoder tiền huấn luyện chưa từng thấy văn bản này.

## Quyền sử dụng và riêng tư

README kèm corpus nêu mục đích phân phối nghiên cứu và yêu cầu ghi nguồn Reuters-21578 Distribution 1.0. Không đóng gói lại corpus trong ZIP dự án. Không suy ra quyền sử dụng thương mại từ việc dữ liệu có trên Kaggle. Tài liệu nghiên cứu có thể chứa tên tổ chức/cá nhân; log và metrics không lưu nguyên văn đầu vào. Dữ liệu nội bộ thật cần quy trình quản lý truy cập/lưu giữ riêng.
