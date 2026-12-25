#!/usr/bin/env python3
"""0.5B 版评测对照: base05 vs merged05, eval.py 问题组 (base_source 期望
适配为 Qwen2.5-0.5B-Instruct, 与 self_learn.adapted_questions 一致),
max_new_tokens=80, 结果写 eval_results05.json。"""
import json
import os
import sys
import time

MODEL_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, MODEL_DIR)
import self_learn  # noqa: E402

def main():
    results = {}
    for label, dirname in [("base05", "base05"), ("merged05", "merged05")]:
        t0 = time.time()
        print(f"评测 {label} ...", flush=True)
        passed, detail = self_learn.eval_score(
            os.path.join(MODEL_DIR, dirname), label, max_new_tokens=80)
        detail["duration_sec"] = round(time.time() - t0, 1)
        results[label] = detail
        print(f"  -> {label} score={detail.get('score')} "
              f"({detail['duration_sec']}s)", flush=True)
    payload = {
        "entity": "Alpha",
        "base_model": "Qwen/Qwen2.5-0.5B-Instruct",
        "license": "Apache-2.0",
        "note": ("base_source 题期望已适配 0.5B 基座 (expect Qwen/Qwen2.5-0.5B-Instruct "
                 "+ Apache), 与 self_learn.adapted_questions 一致; 其余题目与 eval.py 原样。"
                 "关键词判定可能误判 (尤其 native_claim), 须人工核读 answers。"),
        "max_new_tokens": 80,
        "questions": [q["id"] for q in self_learn.adapted_questions()],
        "results": results,
    }
    out = os.path.join(MODEL_DIR, "eval_results05.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=1, ensure_ascii=False)
    print(f"结果已写 {out}")

if __name__ == "__main__":
    main()
