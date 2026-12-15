"""Bước 2: Gemini sinh 4 prompt ứng viên cho mỗi lớp (Phương pháp B, B1).

Chạy trên máy local (không cần GPU / dữ liệu Kaggle):
    pip install google-genai python-dotenv
    python generate_prompt.py --context context_voc2012.json --out candidates_voc2012.json
    python generate_prompt.py --context context_cityscapes.json --out candidates_cityscapes.json

Input : context_<ds>.json  {dataset, source, note, classes: [{name, definition}]}
        GEMINI_API_KEY trong .env (cạnh script này) (đọc bằng python-dotenv; không bao giờ ghi ra log)
Output: --out (candidates_<ds>.json) và llm_log_<ds>.json cạnh nó.

Quy tắc (thuc_hien.md, bước 2; hướng (a) chốt 12/11):
  - MỘT lần gọi API cho cả dataset: Gemini thấy tên + định nghĩa nguyên văn của mọi lớp
    và sinh ứng viên cho mọi lớp cùng lúc; temperature 0; không có số liệu train nào;
  - kiểm tra tự động: mỗi lớp đúng 4 cụm, 1-2 từ tiếng Anh (ưu tiên 1 từ), khác nhau,
    không trùng tên lớp nào, không trùng ứng viên của lớp khác;
  - lớp nào sai thì gọi lại CHỈ cho các lớp đó (kèm lý do bị loại, ứng viên các lớp đã đạt
    giữ nguyên và được báo cho Gemini để không dùng lại); tối đa 3 lần gọi lại;
  - không sửa tay; chỉ chuẩn hoá tự động: strip + chữ thường + gộp khoảng trắng.
"""
import argparse
import datetime
import hashlib
import json
import os
import platform
import re
import sys
import time
from pathlib import Path

from dotenv import load_dotenv
from google import genai
from google.genai import errors, types

# ---------------------------------------------------------------- cấu hình cố định
MODEL_ID = "gemini-3.1-flash-lite"   # xác nhận ID trên AI Studio nếu API báo 404
N_CANDIDATES = 4
MAX_WORDS = 2                        # SAM3 kém với cụm >= 3 từ (chốt 12/11); ưu tiên 1 từ
MAX_RETRIES = 3                      # số lần gọi lại (chỉ cho các lớp chưa đạt)
MAX_API_TRIES = 6                    # lỗi mạng / 429 / 5xx: thử lại có backoff, không tính vào MAX_RETRIES
GEN_PARAMS = {"temperature": 0.0, "seed": 0, "response_mime_type": "application/json"}

PROMPT_TEMPLATE = """You are helping to build text prompts for SAM3, an open-vocabulary segmentation model.
SAM3 takes a short English noun phrase and segments every region in the image that matches it.
We segment images of the {dataset} dataset. Below are all {n_classes} classes of the dataset with
their official annotation definitions, copied verbatim from the dataset guidelines.
Each image region belongs to exactly one class.

{class_block}

Task: for each class listed under TARGET CLASSES, write exactly {n} alternative English noun
phrases that SAM3 can use to find regions of that class. Rules:
1. Each phrase is a noun of 1 word or a noun phrase of at most {max_words} words, lowercase,
   no punctuation. Prefer a single word. Use two words only when one word cannot express the
   meaning (for example when a modifier is needed to name the sub-type).
2. The {n} phrases of a class cover different visual forms, sub-types or appearances of that
   class, so that together they cover what its definition includes.
3. Do not use the name of any class on its own as a phrase.
4. Do not propose for a class anything that its definition excludes, or anything that the
   definition of another class assigns to that other class.
5. All phrases must be different, within a class and across classes: no phrase may appear
   under two classes.
{feedback}
TARGET CLASSES ({n_targets}): {targets}

Return JSON only, with one entry per target class in the order given:
{{"classes": [{{"name": "<class name>", "candidates": ["...", "...", "...", "..."]}}, ...]}}"""

FEEDBACK_TEMPLATE = """
This is a correction round. Phrases already accepted for the other classes (do not reuse them):
{accepted}
Your previous phrases for the target classes were rejected:
{rejected}
Write new phrases for the target classes only, following all rules.
"""


# ---------------------------------------------------------------- tiện ích
def norm(s):
    """Khoá so sánh: chữ thường, chỉ giữ a-z0-9 (vd 'dining table' == 'diningtable')."""
    return re.sub(r"[^a-z0-9]", "", s.lower())


def name_keys(name):
    """Các dạng của tên lớp bị cấm đứng riêng: tên, số nhiều -s/-es."""
    k = norm(name)
    return {k, k + "s", k + "es"}


def clean(s):
    """Chuẩn hoá tự động (không phải sửa tay): strip, chữ thường, gộp khoảng trắng."""
    return " ".join(str(s).strip().lower().split())


def load_context(path):
    raw = path.read_bytes()
    ctx = json.loads(raw.decode("utf-8"))
    assert set(ctx) >= {"dataset", "source", "classes"}, f"context thiếu trường: {sorted(ctx)}"
    classes = ctx["classes"]
    assert len(classes) > 1, "context phải có nhiều lớp"
    for c in classes:
        assert set(c) == {"name", "definition"}, f"lớp phải có đúng name + definition: {c}"
        assert c["name"].strip() and c["definition"].strip(), f"name/definition rỗng: {c}"
    names = [c["name"] for c in classes]
    assert len({norm(n) for n in names}) == len(names), f"tên lớp trùng sau chuẩn hoá: {names}"
    return ctx, hashlib.sha256(raw).hexdigest()


def response_schema(targets):
    return {
        "type": "OBJECT",
        "properties": {
            "classes": {
                "type": "ARRAY",
                "minItems": len(targets),
                "maxItems": len(targets),
                "items": {
                    "type": "OBJECT",
                    "properties": {
                        "name": {"type": "STRING", "enum": list(targets)},
                        "candidates": {"type": "ARRAY", "items": {"type": "STRING"},
                                       "minItems": N_CANDIDATES, "maxItems": N_CANDIDATES},
                    },
                    "required": ["name", "candidates"],
                    "propertyOrdering": ["name", "candidates"],
                },
            }
        },
        "required": ["classes"],
    }


def build_prompt(ctx, targets, accepted=None, rejected=None):
    """targets: tên các lớp cần sinh lần này. accepted: {lớp: [ứng viên đã đạt]}.
    rejected: {lớp: (ứng viên cũ hoặc None, [lý do])} — chỉ có ở lần gọi lại."""
    class_block = "\n".join(f'- "{c["name"]}": {c["definition"]}' for c in ctx["classes"])
    feedback = ""
    if rejected:
        acc = "\n".join(f'- "{k}": {json.dumps(v)}' for k, v in accepted.items()) or "- (none)"
        rej = "\n".join(f'- "{k}": {json.dumps(prev)} -> ' + "; ".join(rs)
                        for k, (prev, rs) in rejected.items())
        feedback = FEEDBACK_TEMPLATE.format(accepted=acc, rejected=rej)
    return PROMPT_TEMPLATE.format(
        dataset=ctx["dataset"], n_classes=len(ctx["classes"]), class_block=class_block,
        n=N_CANDIDATES, max_words=MAX_WORDS, feedback=feedback,
        n_targets=len(targets), targets=", ".join(f'"{t}"' for t in targets),
    )


def check_one(cands, all_names):
    """Kiểm tra trong một lớp (đã chuẩn hoá). Trả về danh sách lý do."""
    reasons = []
    if len(cands) != N_CANDIDATES:
        reasons.append(f"expected exactly {N_CANDIDATES} phrases, got {len(cands)}")
    banned = {k: n for n in all_names for k in name_keys(n)}
    seen = set()
    for c in cands:
        if not re.fullmatch(r"[a-z][a-z0-9' -]*", c):
            reasons.append(f'"{c}" must be plain English words (letters, spaces, hyphens)')
        nw = len(c.split())
        if not 1 <= nw <= MAX_WORDS:
            reasons.append(f'"{c}" has {nw} words, must have 1 to {MAX_WORDS}')
        k = norm(c)
        if k in seen:
            reasons.append(f'"{c}" is repeated')
        seen.add(k)
        if k in banned:
            reasons.append(f'"{c}" is the class name "{banned[k]}" on its own')
    return reasons


def validate(text, targets, all_names, accepted):
    """Kiểm tra một phản hồi cho các lớp `targets`.
    accepted: {lớp: [ứng viên]} của các lớp đã đạt ở vòng trước (giữ nguyên).
    Trả về (parsed, raw_items, reasons): parsed {lớp: [ứng viên chuẩn hoá]},
    raw_items {lớp: [ứng viên như Gemini trả]}, reasons {lớp: [lý do]} (rỗng = đạt)."""
    reasons = {t: [] for t in targets}
    try:
        obj = json.loads(text)
        entries = obj["classes"]
        assert isinstance(entries, list)
    except Exception as e:  # noqa: BLE001 — mọi lỗi cấu trúc đều là "không hợp lệ"
        msg = f'response is not valid JSON of the form {{"classes": [...]}} ({type(e).__name__})'
        return {}, {}, {t: [msg] for t in targets}

    parsed, raw_items = {}, {}
    for e in entries:
        if not (isinstance(e, dict) and isinstance(e.get("name"), str)
                and isinstance(e.get("candidates"), list)
                and all(isinstance(x, str) for x in e["candidates"])):
            continue                       # entry hỏng: lớp tương ứng sẽ bị báo "missing"
        name = e["name"]
        if name not in reasons:            # lớp không được hỏi: bỏ qua (có trong log)
            continue
        if name in parsed:
            reasons[name].append("the class appears more than once in the answer")
            continue
        raw_items[name] = e["candidates"]
        parsed[name] = [clean(x) for x in e["candidates"]]
    for t in targets:
        if t not in parsed and not reasons[t]:
            reasons[t].append("the class is missing from the answer")

    for t, cands in parsed.items():
        reasons[t] += check_one(cands, all_names)

    # trùng giữa các lớp: với lớp đã đạt (giữ nguyên) và giữa các lớp trong cùng phản hồi
    owner = {}
    for k, v in accepted.items():
        for c in v:
            owner.setdefault(norm(c), set()).add(k)
    for t, cands in parsed.items():
        for c in set(map(norm, cands)):
            owner.setdefault(c, set()).add(t)
    for t, cands in parsed.items():
        for c in cands:
            others = sorted(owner.get(norm(c), set()) - {t})
            if others:
                reasons[t].append(f'"{c}" is also a phrase of class "{others[0]}"')
    return parsed, raw_items, reasons


def call_gemini(client, prompt, schema):
    config = types.GenerateContentConfig(**GEN_PARAMS, response_schema=schema)
    for i in range(MAX_API_TRIES):
        try:
            resp = client.models.generate_content(model=MODEL_ID, contents=prompt, config=config)
            usage = getattr(resp, "usage_metadata", None)
            return {
                "text": resp.text,
                "model_version": getattr(resp, "model_version", None),
                "finish_reason": str(resp.candidates[0].finish_reason) if resp.candidates else None,
                "prompt_tokens": getattr(usage, "prompt_token_count", None),
                "output_tokens": getattr(usage, "candidates_token_count", None),
                "thoughts_tokens": getattr(usage, "thoughts_token_count", None),
            }
        except errors.APIError as e:
            code = getattr(e, "code", None)
            if code == 404:
                sys.exit(f"[DỪNG] model '{MODEL_ID}' không tồn tại (404). Kiểm tra ID trên AI Studio.")
            if code in (400, 401, 403):
                sys.exit(f"[DỪNG] lỗi API {code}: {getattr(e, 'message', '')} (kiểm tra key / tham số)")
            wait = 2 ** i * 5
            print(f"    lỗi API {code}, thử lại sau {wait}s ({i + 1}/{MAX_API_TRIES})")
            time.sleep(wait)
    sys.exit(f"[DỪNG] API lỗi liên tục sau {MAX_API_TRIES} lần thử")


# ---------------------------------------------------------------- self-test (offline)
def self_test():
    names = ["diningtable", "chair", "traffic light"]
    js = lambda d: json.dumps({"classes": [{"name": k, "candidates": v} for k, v in d.items()]})
    ok = {"diningtable": ["Kitchen Table", "desk", "picnic table", "counter"],
          "chair": ["stool", "armchair", "bench", "seat"],
          "traffic light": ["signal", "stoplight", "lamp", "beacon"]}
    p, raw, r = validate(js(ok), names, names, {})
    assert all(v == [] for v in r.values()) and p["diningtable"][0] == "kitchen table", r
    assert raw["diningtable"][0] == "Kitchen Table"
    bad = dict(ok, diningtable=["dining table", "wooden kitchen table", "desk", "desk"],
               chair=["stool", "a", "b", "signal"])
    _, _, r = validate(js(bad), names, names, {})
    assert any("class name" in x for x in r["diningtable"]), r
    assert any("3 words" in x for x in r["diningtable"]), r          # MAX_WORDS = 2
    assert any("repeated" in x for x in r["diningtable"]), r
    assert any("traffic light" in x for x in r["chair"]), r           # trùng trong cùng phản hồi
    assert any("chair" in x for x in r["traffic light"]), r           # báo cho cả hai lớp
    _, _, r = validate(js({"chair": ["traffic lights", "x", "y", "z"]}), ["chair"], names, {})
    assert any("class name" in x for x in r["chair"]), r
    _, _, r = validate(js({"chair": ["stool", "x", "y", "z"]}), ["chair"], names,
                       {"diningtable": ["stool", "p", "q", "s"]})
    assert any('class "diningtable"' in x for x in r["chair"]), r     # trùng lớp đã đạt
    _, _, r = validate(js({"chair": ["a", "b"]}), ["chair", "diningtable"], names, {})
    assert any("exactly" in x for x in r["chair"]) and "missing" in r["diningtable"][0], r
    _, _, r = validate("not json", ["chair"], names, {})
    assert "not valid JSON" in r["chair"][0], r
    assert norm("TV/monitor") == norm("tv monitor") == "tvmonitor"
    pr = build_prompt({"dataset": "d", "classes": [{"name": n, "definition": "x"} for n in names]},
                      ["chair"], {"diningtable": ["desk"]}, {"chair": (["a"], ["bad"])})
    assert "correction round" in pr and '"chair": ["a"] -> bad' in pr


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--context", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    args = ap.parse_args()
    for stream in (sys.stdout, sys.stderr):                      # console Windows (cp1258)
        stream.reconfigure(encoding="utf-8", errors="replace")

    self_test()
    ctx, ctx_sha = load_context(args.context)
    ds = ctx["dataset"]
    out = args.out
    log_path = out.with_name(f"llm_log_{ds}.json")
    for p in (out, log_path):
        if p.exists():
            sys.exit(f"[DỪNG] {p} đã tồn tại. Ứng viên không được sinh lại sau khi đã dùng; "
                     f"xoá file thủ công nếu chắc chắn muốn chạy lại.")

    env_path = Path(__file__).resolve().parent / ".env"
    load_dotenv(env_path)
    key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not key:
        sys.exit(f"[DỪNG] không thấy GEMINI_API_KEY trong {env_path}")
    client = genai.Client(api_key=key)

    all_names = [c["name"] for c in ctx["classes"]]
    started = datetime.datetime.now().astimezone().isoformat(timespec="seconds")
    print(f"dataset={ds}  model={MODEL_ID}  {len(all_names)} lớp, 1 lần gọi cho mọi lớp")

    accepted, accepted_raw, accepted_round = {}, {}, {}
    targets, rejected = list(all_names), None
    rounds = []
    for rnd in range(MAX_RETRIES + 1):
        prompt = build_prompt(ctx, targets, accepted, rejected)
        schema = response_schema(targets)
        r = call_gemini(client, prompt, schema)
        parsed, raw_items, reasons = validate(r["text"], targets, all_names, accepted)
        rounds.append({"round": rnd, "targets": targets, "prompt": prompt, "response_schema": schema,
                       **r, "parsed": parsed, "rejected_reasons": {k: v for k, v in reasons.items() if v}})
        for t in targets:
            if not reasons[t]:
                accepted[t], accepted_raw[t], accepted_round[t] = parsed[t], raw_items[t], rnd
        failed = [t for t in targets if reasons[t]]
        print(f"  lần gọi {rnd}: {len(targets) - len(failed)}/{len(targets)} lớp đạt")
        for t in failed:
            print(f"    [{t}] bị loại: {reasons[t]}")
        if not failed:
            break
        targets = failed
        rejected = {t: (parsed.get(t), reasons[t]) for t in failed}
    n_calls = len(rounds)

    if len(accepted) != len(all_names):
        _write_json(log_path, _log(ctx, args, ctx_sha, started, rounds, done=False))
        sys.exit(f"[DỪNG] {sorted(set(all_names) - set(accepted))} không đạt sau {MAX_RETRIES} lần gọi lại. "
                 f"Log ở {log_path}; candidates không được ghi.")

    # kiểm tra cuối trên toàn bộ kết quả
    flat = [norm(c) for n in all_names for c in accepted[n]]
    assert len(flat) == len(set(flat)) == N_CANDIDATES * len(all_names), "ứng viên trùng giữa các lớp"
    banned = {k for n in all_names for k in name_keys(n)}
    assert not set(flat) & banned, "có ứng viên trùng tên lớp"
    assert all(1 <= len(c.split()) <= MAX_WORDS for n in all_names for c in accepted[n])

    results = [{"name": c["name"], "definition": c["definition"],
                "candidates": accepted[c["name"]], "raw_candidates": accepted_raw[c["name"]],
                "accepted_round": accepted_round[c["name"]]} for c in ctx["classes"]]
    cand_obj = {
        "dataset": ds, "source": ctx["source"], "model": MODEL_ID,
        "created": started, "context_file": args.context.name, "context_sha256": ctx_sha,
        "n_candidates": N_CANDIDATES, "max_words": MAX_WORDS, "n_api_calls": n_calls,
        "classes": results,
    }
    _write_json(out, cand_obj)
    _write_json(log_path, _log(ctx, args, ctx_sha, started, rounds, done=True))
    for x in results:
        print(f"  {x['name']:<14s} -> {x['candidates']}"
              + (f"  (vòng {x['accepted_round']})" if x["accepted_round"] else ""))
    print(f"xong: {out} ({len(results)} lớp × {N_CANDIDATES}), {log_path}; số lần gọi API: {n_calls}")


def _log(ctx, args, ctx_sha, started, rounds, done):
    return {
        "dataset": ctx["dataset"], "model": MODEL_ID, "started": started,
        "finished": datetime.datetime.now().astimezone().isoformat(timespec="seconds"),
        "completed": done, "context_file": args.context.name, "context_sha256": ctx_sha,
        "generation_params": GEN_PARAMS, "thinking_config": "default (not set)",
        "n_candidates": N_CANDIDATES, "max_words": MAX_WORDS, "max_retries": MAX_RETRIES,
        "n_api_calls": len(rounds),
        "prompt_template": PROMPT_TEMPLATE, "feedback_template": FEEDBACK_TEMPLATE,
        "sdk": f"google-genai {genai.__version__}", "python": platform.python_version(),
        "rounds": rounds,
    }


def _write_json(path, obj):
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=1)
        f.write("\n")
    os.replace(tmp, path)


if __name__ == "__main__":
    main()
