# Day 17 Memory Systems Analysis

## Kết quả benchmark mẫu

Kết quả dưới đây được tạo bằng offline deterministic mode để test và chấm bài không phụ thuộc API key.

### Standard Benchmark

| Agent | Agent tokens only | Prompt tokens processed | Cross-session recall | Response quality | Memory growth (bytes) | Compactions |
| --- | --- | --- | --- | --- | --- | --- |
| Baseline | 2045 | 16708 | 0.000 | 0.236 | 0 | 0 |
| Advanced | 4950 | 40506 | 0.799 | 0.849 | 476 | 0 |

### Long-Context Stress Benchmark

| Agent | Agent tokens only | Prompt tokens processed | Cross-session recall | Response quality | Memory growth (bytes) | Compactions |
| --- | --- | --- | --- | --- | --- | --- |
| Baseline | 510 | 25100 | 0.000 | 0.235 | 0 | 0 |
| Advanced | 605 | 13459 | 1.000 | 1.000 | 386 | 13 |

## Nhận xét chính

- **Baseline không nhớ dài hạn**: baseline chỉ giữ message theo `thread_id`, nên khi recall sang thread mới thì không có `User.md` để dựa vào. Vì vậy cross-session recall về 0 là đúng kỳ vọng.
- **Advanced nhớ tốt hơn nhờ persistent memory**: advanced trích facts ổn định từ message người dùng, lưu vào `User.md`, rồi dùng lại ở thread mới. Điều này giúp recall và response quality cao hơn baseline.
- **Advanced có thể tốn hơn ở hội thoại ngắn**: trong standard benchmark, advanced phải kéo thêm profile memory vào prompt context. Khi hội thoại chưa đủ dài để compact kích hoạt, chi phí prompt có thể cao hơn baseline.
- **Compact memory có lợi ở hội thoại dài**: trong stress benchmark, advanced kích hoạt compaction 13 lần, giữ recent messages và summary thay vì kéo toàn bộ lịch sử. Vì vậy `Prompt tokens processed` giảm mạnh so với baseline.
- **Memory growth là chi phí thật**: `User.md` tăng theo facts được lưu. Nếu extractor quá tham lam, file memory có thể phình to hoặc chứa fact sai.

## Bonus đã triển khai

- **Conflict handling**: các correction như `không còn làm backend engineer nữa, giờ chuyển sang MLOps engineer` hoặc location đổi từ Huế sang Đà Nẵng sẽ ghi đè fact cũ.
- **Confidence threshold đơn giản**: extractor bỏ qua câu hỏi-only và chỉ lưu các pattern tự mô tả/correction rõ ràng.
- **Entity extraction tốt hơn**: trích được name, location, profession, response style, drink, food, pet, interests.
- **Memory decay nhẹ**: profile dùng key-value upsert, mỗi field chỉ giữ giá trị mới nhất thay vì giữ nhiều fact cũ mâu thuẫn. `User.md` cũng có metadata `updated_at`, `confidence`, và `decay_policy` để reviewer thấy rõ chính sách memory.

## Cách chạy

```bash
python -m pytest src/test_agents.py
python src/benchmark.py
```

Nếu muốn dùng Gemini live provider, đặt biến môi trường hoặc `.env`:

```bash
LLM_PROVIDER=gemini
LLM_MODEL=gemini-2.5-flash-lite
GEMINI_API_KEY=your_api_key_here
```

Offline mode vẫn là đường chạy bắt buộc cho test và benchmark ổn định.
