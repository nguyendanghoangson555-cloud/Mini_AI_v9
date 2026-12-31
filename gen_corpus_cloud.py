"""Sinh dữ liệu hỏi-đáp tiếng Việt bằng API cloud để bổ sung corpus_vi.txt.

Chỉ dùng thư viện chuẩn + cloud_client.py. Dữ liệu sinh ra được lọc trùng theo
corpus hiện có, kiểm tra độ dài/chất lượng, rồi ghi thêm vào corpus_vi.txt sau
khi sao lưu bản cũ vào backups/.

Ví dụ:
    python gen_corpus_cloud.py --n 150
    python gen_corpus_cloud.py --n 40 --batch 10 --dry-run
    python gen_corpus_cloud.py --model groq:openai/gpt-oss-120b
"""

import argparse
import json
import os
import random
import re
import shutil
import sys
from datetime import datetime

ROOT = os.path.dirname(os.path.abspath(__file__))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import cloud_client as cc
from local_v3 import apply_prompt_tag

CORPUS_PATH = os.path.join(ROOT, "corpus_vi.txt")
BACKUP_ROOT = os.path.join(ROOT, "backups")

# Thứ tự ưu tiên provider/model khi gọi API cloud.
PREFERRED_MODELS = [
    "gemini:gemini-3.5-flash-lite",
    "gemini:gemini-3.1-flash-lite",
    "groq:openai/gpt-oss-120b",
    "groq:qwen/qwen3.8-27b",
    "groq:openai/gpt-oss-20b",
    "openrouter:openrouter/free",
]

DIACRITIC_RE = re.compile(
    r"[ăâđêôơưáàảãạấầẩẫậắằẳẵặéèẻẽẹếềểễệíìỉĩịóòỏõọốồổỗộớờởỡợúùủũụứừửữựýỳỷỹỵ]",
    re.IGNORECASE,
)

TOPICS = [
    {
        "name": "tiếng Việt và kiến thức phổ thông",
        "require_viet": True,
        "aspects": [
            "ngữ pháp câu", "thành ngữ - tục ngữ", "chính tả dễ sai",
            "từ đồng nghĩa - trái nghĩa", "địa lý Việt Nam", "lịch sử Việt Nam",
            "khoa học đời sống", "sức khỏe thường thức", "mẹo học tập", "giao tiếp ứng xử",
        ],
    },
    {
        "name": "Đắk Lắk, Buôn Ma Thuột và an toàn máy cắt laser Falcon",
        "require_viet": True,
        "aspects": [
            "địa danh Đắk Lắk", "văn hóa Tây Nguyên", "cà phê Buôn Ma Thuột",
            "nông sản địa phương", "an toàn khi vận hành máy cắt laser",
            "bảo dưỡng máy cắt laser", "phòng cháy khi cắt laser", "vật liệu cắt an toàn",
        ],
    },
    {
        "name": "lập trình, hệ thống mạng và STEM",
        "require_viet": True,
        "aspects": [
            "Python cơ bản", "sửa lỗi Python", "hệ thống mạng LAN/Wi-Fi",
            "RAG và mô hình AI nhỏ", "toán logic", "xác suất thống kê",
            "Git cơ bản", "tối ưu hiệu năng máy yếu",
        ],
    },
    {
        "name": "kỹ năng trợ lý thường ngày",
        "require_viet": False,
        "aspects": [
            "chào hỏi", "cảm ơn và xin lỗi", "hỏi giờ và ngày",
            "hướng dẫn dùng ứng dụng", "gợi ý lịch trình trong ngày",
            "giải thích ngắn gọn dễ hiểu", "động viên tinh thần",
        ],
    },
]


def pick_models(forced=""):
    """Chọn danh sách model cloud theo thứ tự ưu tiên, chỉ gồm provider đã có key."""
    available = {m["name"] for m in cc.list_configured_cloud_models()}
    if forced:
        return [forced]
    ordered = [m for m in PREFERRED_MODELS if m in available]
    ordered += [m for m in sorted(available) if m not in ordered]
    return ordered


def build_prompt(topic, aspects, n):
    return (
        "Bạn là chuyên gia tạo dữ liệu huấn luyện cho một trợ lý AI tiếng Việt chạy offline.\n"
        f"Hãy tạo đúng {n} cặp hỏi-đáp tiếng Việt thuộc chủ đề: {topic['name']}.\n"
        f"Tập trung vào các khía cạnh: {', '.join(aspects)}.\n\n"
        "YÊU CẦU:\n"
        "- Câu hỏi tự nhiên như người dùng thật sự hỏi, dài 10-120 ký tự.\n"
        "- Câu trả lời chính xác, hữu ích, 1-3 câu, dài 50-300 ký tự.\n"
        "- Câu trả lời KHÔNG xuống dòng, KHÔNG dùng markdown, KHÔNG chèn link.\n"
        "- Các cặp hỏi-đáp phải khác nhau, không trùng lặp ý.\n\n"
        'CHỈ trả về DUY NHẤT một mảng JSON hợp lệ dạng:\n'
        '[{"q": "câu hỏi", "a": "câu trả lời"}, ...]\n'
        "Không thêm giải thích hay ký tự nào khác ngoài mảng JSON."
    )


def call_cloud(model_id, prompt, temperature=0.85):
    messages = [{"role": "user", "content": prompt}]
    if model_id.startswith("gemini:"):
        return cc.call_gemini(model_id, messages, temperature=temperature, timeout=120)["reply"]
    if model_id.startswith("groq:"):
        return cc.call_groq(model_id, messages, temperature=temperature, timeout=120)["reply"]
    if model_id.startswith("openrouter:"):
        return cc.call_openrouter(model_id, messages, temperature=temperature, timeout=120)["reply"]
    raise RuntimeError(f"Model không được hỗ trợ: {model_id}")


def parse_pairs(text):
    """Bóc mảng JSON các cặp hỏi-đáp khỏi phản hồi của model."""
    s = (text or "").replace("```json", "```").strip()
    if s.startswith("```"):
        s = s[3:]
    if s.endswith("```"):
        s = s[:-3]
    start = s.find("[")
    end = s.rfind("]")
    if start == -1 or end <= start:
        return []
    try:
        data = json.loads(s[start:end + 1])
    except Exception:
        return []
    pairs = []
    for item in data if isinstance(data, list) else []:
        if isinstance(item, dict):
            pairs.append((str(item.get("q") or ""), str(item.get("a") or "")))
    return pairs


def clean_text(text):
    s = re.sub(r"\s+", " ", str(text or "")).strip()
    s = re.sub(r"^\[(?:GEN|AUTO|V62|V63)\]\s*", "", s)
    return s.strip(' "\'“”')


def is_ok(question, answer, require_viet):
    if not (8 <= len(question) <= 160):
        return False
    if not (30 <= len(answer) <= 400):
        return False
    blob = f"{question} {answer}"
    if any(ch in blob for ch in "{}[]<>`|\\"):
        return False
    if "http" in blob.lower():
        return False
    if len(re.findall(r"[^\W\d_]", blob, re.UNICODE)) < 12:
        return False
    if require_viet and not DIACRITIC_RE.search(blob):
        return False
    return True


def load_existing_keys():
    """Tập khoá chuẩn hoá của mọi dòng đã có trong corpus để lọc trùng."""
    keys = set()
    if not os.path.isfile(CORPUS_PATH):
        return keys
    with open(CORPUS_PATH, "r", encoding="utf-8-sig", errors="replace") as f:
        raw = f.read().replace("\ufeff", "")
    for block in re.split(r"\n\s*\n+", raw):
        for line in block.splitlines():
            line = line.strip()
            if not line:
                continue
            for pref in ("Người dùng:", "Trợ lý:", "Suy luận:", "Hỏi:", "Đáp:"):
                if line.startswith(pref):
                    line = line[len(pref):]
                    break
            key = clean_text(line).lower()
            if len(key) >= 8:
                keys.add(key)
    return keys


def main():
    parser = argparse.ArgumentParser(description="Sinh dữ liệu hỏi-đáp vào corpus_vi.txt bằng API cloud")
    parser.add_argument("--n", type=int, default=150, help="Số cặp hỏi-đáp muốn sinh thêm")
    parser.add_argument("--batch", type=int, default=10, help="Số cặp yêu cầu mỗi lần gọi API")
    parser.add_argument("--model", default="", help="Ép dùng một model, ví dụ groq:openai/gpt-oss-120b")
    parser.add_argument("--dry-run", action="store_true", help="Chỉ in kết quả, không ghi vào corpus")
    parser.add_argument("--seed", type=int, default=None, help="Cố định ngẫu nhiên chọn khía cạnh")
    args = parser.parse_args()

    models = pick_models(args.model)
    if not models:
        print("[LỖI] Chưa cấu hình API key cloud nào (cloud_config.json hoặc biến môi trường).")
        sys.exit(1)
    if args.seed is not None:
        random.seed(args.seed)

    print(f"[MODEL] Ưu tiên: {models[0]}")
    if len(models) > 1:
        print(f"        Dự phòng: {', '.join(models[1:])}")

    seen = load_existing_keys()
    print(f"[CORPUS] {len(seen)} dòng hiện có trong corpus_vi.txt sẽ dùng để lọc trùng.")

    collected = []
    kept = 0
    dropped = 0
    duplicates = 0
    target = max(1, args.n)
    n_batches = max(1, (target + args.batch - 1) // args.batch)
    max_attempts = n_batches * len(models) + 4

    attempt = 0
    batch_idx = 0
    while len(collected) < target and attempt < max_attempts:
        attempt += 1
        topic = TOPICS[batch_idx % len(TOPICS)]
        aspects = topic["aspects"]
        size = min(4, len(aspects))
        offset = (batch_idx * size) % len(aspects)
        chosen = [aspects[(offset + i) % len(aspects)] for i in range(size)]
        want = min(args.batch, target - len(collected))
        model_id = models[(batch_idx + attempt) % len(models)]

        print(f"\n[GỌI {attempt}] {model_id} | {topic['name']} | cần {want} cặp | khía cạnh: {', '.join(chosen)}")
        try:
            reply = call_cloud(model_id, build_prompt(topic, chosen, want))
        except Exception as exc:
            print(f"  -> Lỗi API: {exc}")
            continue

        pairs = parse_pairs(reply)
        if not pairs:
            print("  -> Không bóc được JSON hợp lệ, bỏ qua lượt này.")
            continue

        added = 0
        for raw_q, raw_a in pairs:
            question = clean_text(raw_q)
            answer = clean_text(raw_a)
            if not is_ok(question, answer, topic["require_viet"]):
                dropped += 1
                continue
            key = question.lower()
            if key in seen:
                duplicates += 1
                continue
            seen.add(key)
            collected.append((question, answer))
            kept += 1
            added += 1
            if len(collected) >= target:
                break
        print(f"  -> Nhận {len(pairs)} cặp, giữ thêm {added}, tổng {len(collected)}/{target}")
        batch_idx += 1

    print("\n===== THỐNG KÊ =====")
    print(f"Giữ lại   : {kept}")
    print(f"Loại chất lượng: {dropped}")
    print(f"Loại trùng     : {duplicates}")

    if not collected:
        print("[DỪNG] Không có cặp nào đạt yêu cầu, không ghi gì vào corpus.")
        sys.exit(1)

    print("\n----- Xem trước 10 cặp đầu tiên -----")
    for question, answer in collected[:10]:
        print(f"Người dùng: [GEN] {question}")
        print(f"Trợ lý: {answer}\n")

    if args.dry_run:
        print("[DRY-RUN] Không ghi vào corpus_vi.txt.")
        return

    if not os.path.isfile(CORPUS_PATH):
        print(f"[LỖI] Không tìm thấy {CORPUS_PATH}")
        sys.exit(1)
    os.makedirs(BACKUP_ROOT, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    backup_path = os.path.join(BACKUP_ROOT, f"corpus_vi.pre_gen_{stamp}.txt")
    shutil.copy2(CORPUS_PATH, backup_path)
    print(f"[BACKUP] {backup_path}")

    with open(CORPUS_PATH, "a", encoding="utf-8") as f:
        for question, answer in collected:
            f.write(f"\n\nNgười dùng: {apply_prompt_tag(question)}\nTrợ lý: {answer}\n")

    print(f"[GHI] Đã thêm {len(collected)} cặp vào {CORPUS_PATH}")
    print("Bước tiếp theo: chạy auto_train_on_boot.bat (shuffle + train) rồi eval_mini_ai.py")


if __name__ == "__main__":
    main()
