# Hướng dẫn dùng server HPC (PBS) — dùng chung cho mọi project

Tài liệu này mô tả server và cách làm việc chung, không gắn với một bài cụ thể. Khi dùng cho project khác, chỉ cần thay `<repo>` và tên script.

## 1. Môi trường

| Mục | Giá trị |
|---|---|
| Server | UTS iHPC, trình lập lịch PBS, login node `hpc-login02`, user `u26010963` |
| Thư mục làm việc | `~/ihpc_data/hkieu/<repo>` (server cũ: `/data/hkieu/<repo>`, chạy trong tmux) |
| Conda env | `Astar` (đã cài unsloth, torch, transformers) |
| Python path | `cd ~/ihpc_data/hkieu/<repo> && export PYTHONPATH=$PWD/src` (đặt lại sau mỗi lần login / pull) |
| Code local (Windows) | `C:\Users\26010963\Desktop\LocalDoc\<repo>` |

## 2. Quy trình cập nhật code

1. Sửa code ở local, rồi `git add … && git commit -m "…" && git push`.
2. Trên server: `git pull && export PYTHONPATH=$PWD/src`.
3. Kiểm tra đúng phiên bản trước khi submit, ví dụ `grep -n "VERSION =" <file>` hoặc `git log -1 --oneline`. Lỗi hay gặp nhất là quên push/pull, nên job chạy code cũ.
4. Chạy unit test nhanh: `python -m unittest tests.<module> 2>&1 | tail -1`.
5. Line ending: file tạo trên Windows có thể là CRLF (`.pbs`, một số `.py`). Giữ nguyên kiểu line ending của từng file khi sửa; kiểm tra bằng `file <f>` hoặc `grep -c $'\r' <f>`.

## 3. Lệnh PBS

```bash
qsub -l walltime=01:00:00 -N <tên_ngắn> -v "VAR1=a,VAR2=b c d" scripts/<job>.pbs   # in ra job id
qstat -u $USER                     # job đang chạy / chờ
qdel <jobid>                       # huỷ job
T=$(qsub ... a.pbs); qsub -W depend=afterok:$T ... b.pbs   # b chạy sau khi a xong và thành công
```

- Biến truyền qua `-v` được đọc trong `.pbs`. Giá trị có dấu cách (ví dụ danh sách mode) để trong ngoặc kép của cả chuỗi `-v`.
- Log mặc định là `<tên>.o<jobid>` / `<tên>.e<jobid>` trong thư mục submit.

## 4. Quy tắc chạy job

- Mỗi user chạy được **tối đa khoảng 6 job cùng lúc**. Nên gộp nhiều cấu hình / mode vào một job thay vì tách nhỏ.
- **Xin walltime ngắn** (khoảng 1h cho mỗi job inference/rerank) để được xếp lịch sớm. Job dài (precompute, gán tag) thì ước lượng thời gian trước, thường 2–6h.
- Không chèn `sleep` giữa các lần submit. Khi cần chạy nối tiếp thì dùng `-W depend=afterok`.
- Mỗi job dùng **một thư mục output riêng** (`RUN_DIR`). Hai job ghi chung một thư mục sẽ ghi đè lẫn nhau.
- Cache nên viết dạng resumable (`.jsonl` có nhãn phiên bản prompt), để job bị dừng thì chạy lại tiếp từ chỗ cũ, còn đổi prompt thì không lẫn kết quả cũ.
- Job CPU nhẹ (chấm điểm, phân tích) chạy thẳng trên login node được; job GPU/LLM thì submit qua PBS.

## 5. Kiểm tra trước khi đọc kết quả

1. Đợi `qstat -u $USER` trống, hoặc không còn job liên quan, rồi mới chạy lệnh kiểm tra / report. Kiểm tra lúc job chưa xong sẽ ra số sai hoặc ghi đè file output.
2. Tìm lỗi trong log: `grep -lE "Traceback|Error|Killed" *.e* *.o* | tail`, rồi `tail -30 <log>`.
3. Kiểm tra số lượng output (số user / số item) khớp với kỳ vọng, rồi mới đọc metric.
4. Khi dùng biến shell trong `grep`, luôn kiểm tra biến không rỗng, vì `grep "$f"` với `f` rỗng sẽ treo chờ stdin: `[ -n "$f" ] && grep ... "$f"`.
5. Trước khi chạy lại một bước sinh file chung (ví dụ `item_tags.json`), backup bản cũ: `cp x.json x_v3.json`.

## 6. Thói quen làm việc với Claude

- Trả lời bằng tiếng Việt, đưa lệnh chạy trực tiếp được (không viết file bash riêng nếu không cần).
- Sửa code: Claude ghi vào repo local qua kết nối máy tính; người dùng tự commit, push rồi pull trên server.
- Luôn báo trước số job sẽ submit và tổng thời gian ước tính, sao cho vừa giới hạn 6 job.
