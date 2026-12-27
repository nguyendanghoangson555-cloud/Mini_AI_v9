"""Automated smoke/eval suite for Mini Gemini Local AI v7.2.

Checks:
1. RAG BM25 retrieval accuracy (corpus_vi.txt & notes/)
2. Autonomous agent tool routing (true positives & false positives)
3. Local PyTorch inference: mini-ai-v3 and mini-ai-word-v4 (if trained)
"""
import io
import os
import sys
import time
from contextlib import redirect_stdout

ROOT = os.path.dirname(os.path.abspath(__file__))
LAST_EVAL_PATH = os.path.join(ROOT, "last_eval.txt")
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import agent_tools
import local_v3
import local_word_v4
import rag


def check(label, ok, detail=""):
    status = "PASS" if ok else "FAIL"
    print(f"[{status}] {label}" + (f" -> {detail}" if detail else ""))
    return 1 if ok else 0


def main():
    buf = io.StringIO()
    passed, total = _run_eval(buf)
    text = buf.getvalue()
    print(text, end="")
    try:
        with open(LAST_EVAL_PATH, "w", encoding="utf-8") as f:
            f.write(text)
    except Exception:
        pass
    sys.exit(0 if passed == total else 1)


def _run_eval(out_buf):
    passed = 0
    total = 0
    with redirect_stdout(out_buf):
        passed, total = _run_eval_inner()
    return passed, total


def _run_eval_inner():
    passed = 0
    total = 0

    print("=== 1. RAG BM25 Evaluation ===")
    rag_tests = [
        ("Đắk Lắk có gì nổi bật?", "Chư Yang Lak"),
        ("Buôn Ma Thuột có gì nổi bật?", "thủ phủ cà phê"),
        ("an toàn máy cắt laser Falcon", "PVC"),
        ("RAG Mini Gemini v7.2", "corpus_vi.txt"),
    ]
    for query, expected in rag_tests:
        total += 1
        hits = rag.search_rag(query, top_k=2)
        blob = " ".join(h["text"] for h in hits)
        ok = expected.lower() in blob.lower()
        top_info = f"{hits[0]['source']} (score={hits[0]['score']})" if hits else "no hits"
        passed += check(f"RAG: {query}", ok, top_info)

    print("\n=== 2. Agent Tool Routing Evaluation ===")
    tool_tests = [
        ("kiểm tra cú pháp web_app.py", True, "check_python_syntax"),
        ("bây giờ là mấy giờ rồi?", True, "get_time"),
        ("ổ cứng còn bao nhiêu dung lượng?", True, "get_system_info"),
        ("Hôm nay mình học về hệ thống mạng rất vui", False, None),
        ("Kể cho mình nghe một câu chuyện ngắn", False, None),
    ]
    for prompt, should_trigger, expect_prefix in tool_tests:
        total += 1
        res = agent_tools.run_autonomous_tools(prompt)
        names = [n for n, _ in res]
        if should_trigger:
            ok = any(expect_prefix in n for n in names)
        else:
            ok = len(names) == 0
        passed += check(f"TOOL: {prompt}", ok, str(names))

    print("\n=== 3. Local Model Evaluation ===")
    model_tests = [
        ("Đắk Lắk có gì nổi bật?", ("chư yang lak", "cao nguyên bazan")),
        ("Buôn Ma Thuột có gì nổi bật?", ("thủ phủ cà phê", "tỉnh lỵ")),
        ("Chào bạn, bạn là ai?", ("mini", "cục bộ")),
    ]
    if os.path.exists(local_v3.PTH_PATH) and os.path.exists(local_v3.VOCAB_PATH):
        for q, kws in model_tests:
            total += 1
            t0 = time.time()
            out = local_v3.generate_local_v3(q, max_new_tokens=160, temperature=0.0)
            dt = round(time.time() - t0, 2)
            low = out["reply"].lower()
            ok = any(k in low for k in kws)
            passed += check(f"v3 ({dt}s): {q}", ok, out["reply"][:100])
    else:
        print("[SKIP] mini-ai-v3 weights not found.")

    if local_word_v4.is_word_v4_available():
        for q, kws in model_tests:
            total += 1
            t0 = time.time()
            out = local_word_v4.generate_word_v4(q, max_new_tokens=40, temperature=0.0)
            dt = round(time.time() - t0, 2)
            low = out["reply"].lower()
            ok = any(k in low for k in kws)
            passed += check(f"word-v4 ({dt}s): {q}", ok, out["reply"][:100])
    else:
        print("[SKIP] mini-ai-word-v4 weights not found.")

    print(f"\n=== SUMMARY: {passed}/{total} PASSED ===")
    return passed, total


if __name__ == "__main__":
    main()
