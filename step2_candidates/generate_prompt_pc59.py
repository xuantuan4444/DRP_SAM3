"""Bước 2 PC-59 (phần 2/2): Gemini sinh 4 prompt ứng viên cho mỗi lớp PC-59, chia theo nghĩa (Phương pháp B, B1).

Chạy trên máy local (không cần GPU / dữ liệu Kaggle), sau build_context_pc59.py:
    pip install google-genai python-dotenv
    python generate_prompt_pc59.py --context context_pc59.json --out candidates_pc59.json

Input : context_pc59.json (build_context_pc59.py): classes [{name, definition}] với definition là chuỗi guideline
        (19 lớp VOC) hoặc danh sách gloss WordNet (40 lớp, 1-4 nghĩa); senses[<lớp>] = synset ID cùng thứ tự.
        GEMINI_API_KEY trong .env (cạnh script này) (đọc bằng python-dotenv; không bao giờ ghi ra log).
Output: --out (candidates_pc59.json) và llm_log_pc59.json cạnh nó.

Quy tắc (thuc_hien.md bước 8, chốt 21–23/11). Giống generate_prompt.py (VOC / City):
  - MỘT lần gọi API cho cả dataset, Gemini thấy tên + định nghĩa nguyên văn của mọi lớp; temperature 0, seed 0;
    cùng model; không có số liệu train nào; lớp nào sai thì gọi lại CHỈ cho lớp đó kèm lý do (tối đa 3 lần);
  - mỗi lớp đúng 4 cụm, khác nhau, không trùng tên lớp nào, không trùng ứng viên của lớp khác;
  - không sửa tay; chỉ chuẩn hoá tự động: strip + chữ thường + gộp khoảng trắng.
Khác (riêng PC-59):
  - template riêng: PASCAL-Context không có định nghĩa lớp; lớp VOC dùng guideline VOC, lớp khác dùng các nghĩa
    WordNet đánh số (1), (2), ...; ta không biết dataset dùng nghĩa nào, nên sinh cho MỌI nghĩa và để dữ liệu
    (B1 trên fit + cổng holdout) loại nghĩa sai;
  - 4 cụm chia đều cho các nghĩa, mỗi nghĩa >= 1, nghĩa đứng trước (dùng nhiều hơn) nhận phần dư:
    1 nghĩa 4; 2 nghĩa 2+2; 3 nghĩa 2+1+1; 4 nghĩa 1+1+1+1 (cách (i-a), chốt 23/11). Gemini ghi số nghĩa cho
    từng cụm; script kiểm đúng hạn mức và ghi synset ID vào output;
  - quy tắc số từ GIỐNG HỆT VOC / City: tối đa MAX_WORDS = 2 từ, ưu tiên 1 từ, 2 từ chỉ khi 1 từ không diễn đạt
    được (bản v3, chốt 23/11);
  - thêm (khác VOC / City duy nhất về định dạng): mọi từ phải có trong từ điển WordNet 3.0 (nltk), để chặn từ
    ghép bị dính liền (`schoolbus`); template cấm dính liền từ ghép và cấm chỉ viết từ bổ nghĩa của tên 2 từ
    (`plastic` thay cho `plastic bottle`). Lịch sử, mọi bản trước mọi lần chạy SAM3: v1 (câu VOC, chưa kiểm từ
    điển) ra 236/236 cụm 1 từ, 20 từ dính liền; v2 (bỏ "ưu tiên 1 từ" + kiểm từ điển) ra 236/236 cụm 2 từ, nhiều
    cụm độn (`sleeping cat`, `liquid water`); v3 = câu VOC + kiểm từ điển, cam kết đóng băng (chỉ luật máy
    được loại);
  - tên lớp ở dạng gốc WordNet cũng bị cấm đứng riêng (shelves -> shelf).
candidates_pc59.json giữ trường `candidates` (danh sách chuỗi, như VOC / City, cho b1_pool) và thêm `senses`
(synset ID của từng cụm) + `sense_index` (1..số nghĩa).
"""
import argparse
import collections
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
from nltk.corpus import wordnet as wn
from google.genai import errors, types

# ---------------------------------------------------------------- cấu hình cố định
MODEL_ID = "gemini-3.1-flash-lite"   # cùng model với VOC / City
N_CANDIDATES = 4
MAX_WORDS = 2                        # = VOC / City: ưu tiên 1 từ, tối đa 2 (v3, chốt 23/11)
WORDNET_VERSION = "3.0"
GENERATION = ("v3 (23/11), frozen whatever passes the automatic checks. All versions were made before any SAM3 run. "
              "v1 (candidates_pc59_v1.json): VOC/City word rule, no dictionary check -> 236/236 one-word phrases, "
              "20 glued compounds that are not dictionary words (e.g. schoolbus), bare modifiers (plastic for "
              "plastic bottle). v2 (candidates_pc59_v2.json): no single-word preference + dictionary check -> "
              "236/236 two-word phrases, many padded (sleeping cat, liquid water). v3: the VOC/City word rule "
              "verbatim + the dictionary check and the compound rule")
MAX_RETRIES = 3                      # số lần gọi lại (chỉ cho các lớp chưa đạt)
MAX_API_TRIES = 6                    # lỗi mạng / 429 / 5xx: thử lại có backoff, không tính vào MAX_RETRIES
GEN_PARAMS = {"temperature": 0.0, "seed": 0, "response_mime_type": "application/json"}
DATASET_TEXT = "PASCAL-Context (59 classes)"
VOC_SENSE = "voc_guideline"

PROMPT_TEMPLATE = """You are helping to build text prompts for SAM3, an open-vocabulary segmentation model.
SAM3 takes a short English noun phrase and segments every region in the image that matches it.
We segment photos of the {dataset} dataset: everyday indoor and outdoor scenes, where every labelled
region belongs to exactly one of the {n_classes} classes below (objects such as cars or cups, and
surfaces or materials such as sky, grass, wall or wood).

The dataset publishes no class definitions, so each class comes with one of two kinds of definition:
- "VOC guideline": the class also exists in PASCAL VOC; the text is the official VOC annotation
  guideline for it, copied verbatim. It has a single sense, numbered (1).
- "dictionary senses": the senses of the class name as a noun, copied verbatim from the WordNet 3.0
  dictionary, most common first, numbered (1), (2), ... We do not know which sense the dataset uses;
  this will be decided later from data. So you must write phrases for EVERY listed sense.

{class_block}

Task: for each class listed under TARGET CLASSES, write exactly {n} English noun phrases that SAM3
can use to find regions of that class, and give for each phrase the number of the sense it is
written for. Rules:
1. Each phrase is a noun of 1 word or a noun phrase of at most {max_words} words, lowercase,
   no punctuation. Prefer a single word. Use two words only when one word cannot express the
   meaning (for example when a modifier is needed to name the sub-type).
   Every word must be an ordinary English dictionary word: write a compound noun as separate words
   ("school bus", not "schoolbus"), and never write only the modifier of a two-word name ("plastic"
   instead of "plastic bottle").
2. Each phrase names something that is visible in a photo and that fits the definition of the sense
   it is written for. Name the visible thing; do not paraphrase the definition.
3. For each class, the number of phrases per sense is fixed and given under TARGET CLASSES. When a
   sense gets several phrases, they cover different visual forms, sub-types or appearances of what
   that sense describes.
4. Do not use the name of any class on its own as a phrase (nor its singular or plural form).
5. Do not propose for a class anything that its definition excludes, or anything that the definition
   of another class assigns to that other class, unless one of the listed senses of the class itself
   is that thing.
6. All phrases must be different, within a class and across classes: no phrase may appear under two
   classes.
{feedback}
TARGET CLASSES ({n_targets}), with the required number of phrases per sense:
{targets}

Return JSON only, with one entry per target class in the order given:
{{"classes": [{{"name": "<class name>", "candidates": [{{"phrase": "...", "sense": 1}}, ...]}}, ...]}}"""

FEEDBACK_TEMPLATE = """
This is a correction round. Phrases already accepted for the other classes (do not reuse them):
{accepted}
Your previous phrases for the target classes were rejected:
{rejected}
Write new phrases for the target classes only, following all rules.
"""


# ---------------------------------------------------------------- tiện ích
def norm(s):
    """Khoá so sánh: chữ thường, chỉ giữ a-z0-9 (vd 'potted plant' == 'pottedplant')."""
    return re.sub(r"[^a-z0-9]", "", s.lower())


def name_keys(name, lemma=None):
    """Các dạng của tên lớp bị cấm đứng riêng: tên, số nhiều -s/-es, dạng gốc WordNet (shelves -> shelf)."""
    out = set()
    for w in {name, lemma or name}:
        k = norm(w)
        out |= {k, k + "s", k + "es"}
    return out


def clean(s):
    """Chuẩn hoá tự động (không phải sửa tay): strip, chữ thường, gộp khoảng trắng."""
    return " ".join(str(s).strip().lower().split())


def quotas(n_senses):
    """Số cụm cho từng nghĩa (1..n_senses): chia đều N_CANDIDATES, mỗi nghĩa >= 1, nghĩa đứng trước nhận phần dư."""
    assert 1 <= n_senses <= N_CANDIDATES, n_senses
    return {i + 1: N_CANDIDATES // n_senses + (1 if i < N_CANDIDATES % n_senses else 0) for i in range(n_senses)}


def load_context(path):
    raw = path.read_bytes()
    ctx = json.loads(raw.decode("utf-8"))
    assert ctx.get("dataset") == "pc59", f"context không phải PC-59: {ctx.get('dataset')}"
    assert set(ctx) >= {"dataset", "source", "classes", "senses", "wordnet"}, f"context thiếu trường: {sorted(ctx)}"
    classes = ctx["classes"]
    assert len(classes) == 59, len(classes)
    for c in classes:
        assert set(c) == {"name", "definition"}, f"lớp phải có đúng name + definition: {c}"
        d, s = c["definition"], ctx["senses"][c["name"]]
        if isinstance(d, str):
            assert d.strip() and s == [VOC_SENSE], f"lớp VOC sai: {c['name']}"
        else:
            assert isinstance(d, list) and 1 <= len(d) <= N_CANDIDATES and all(x.strip() for x in d), c
            assert len(s) == len(d) and VOC_SENSE not in s, f"senses lệch definition: {c['name']}"
    names = [c["name"] for c in classes]
    assert len({norm(n) for n in names}) == len(names), f"tên lớp trùng sau chuẩn hoá: {names}"
    return ctx, hashlib.sha256(raw).hexdigest()


def n_senses(ctx, name):
    return len(ctx["senses"][name])


def response_schema(targets):
    """Chỉ ép cấu trúc JSON. Không có enum tên lớp, không minItems / maxItems: với 59 lớp và danh sách lồng nhau,
    API trả lỗi 400 "too many states" (lần chạy 23/11). Số lớp, tên lớp, 4 cụm / lớp và hạn mức theo nghĩa
    đều do validate() kiểm; sai thì gọi lại lớp đó. `targets` giữ trong chữ ký để giống generate_prompt.py."""
    return {
        "type": "OBJECT",
        "properties": {
            "classes": {
                "type": "ARRAY",
                "items": {
                    "type": "OBJECT",
                    "properties": {
                        "name": {"type": "STRING"},
                        "candidates": {
                            "type": "ARRAY",
                            "items": {"type": "OBJECT",
                                      "properties": {"phrase": {"type": "STRING"}, "sense": {"type": "INTEGER"}},
                                      "required": ["phrase", "sense"], "propertyOrdering": ["phrase", "sense"]},
                        },
                    },
                    "required": ["name", "candidates"],
                    "propertyOrdering": ["name", "candidates"],
                },
            }
        },
        "required": ["classes"],
    }


def class_block(ctx):
    lines = []
    for c in ctx["classes"]:
        d = c["definition"]
        if isinstance(d, str):
            lines.append(f'- "{c["name"]}" (VOC guideline): (1) {d}')
        else:
            lines.append(f'- "{c["name"]}" (dictionary senses):')
            lines += [f"    ({i}) {g}" for i, g in enumerate(d, start=1)]
    return "\n".join(lines)


def target_lines(ctx, targets):
    out = []
    for t in targets:
        q = quotas(n_senses(ctx, t))
        out.append(f'- "{t}": ' + ", ".join(f"sense ({s}) x {k}" for s, k in q.items()))
    return "\n".join(out)


def build_prompt(ctx, targets, accepted=None, rejected=None):
    """targets: tên các lớp cần sinh lần này. accepted: {lớp: [[cụm, nghĩa], ...] đã đạt}.
    rejected: {lớp: (câu trả lời cũ hoặc None, [lý do])} — chỉ có ở lần gọi lại."""
    feedback = ""
    if rejected:
        acc = "\n".join(f'- "{k}": {json.dumps([p for p, _ in v])}' for k, v in accepted.items()) or "- (none)"
        rej = "\n".join(f'- "{k}": {json.dumps(prev)} -> ' + "; ".join(rs) for k, (prev, rs) in rejected.items())
        feedback = FEEDBACK_TEMPLATE.format(accepted=acc, rejected=rej)
    return PROMPT_TEMPLATE.format(
        dataset=DATASET_TEXT, n_classes=len(ctx["classes"]), class_block=class_block(ctx),
        n=N_CANDIDATES, max_words=MAX_WORDS, feedback=feedback,
        n_targets=len(targets), targets=target_lines(ctx, targets),
    )


def in_dictionary(word):
    """Từ có trong WordNet 3.0 (mọi từ loại, kể cả dạng biến cách: heavens -> heaven)."""
    return bool(wn.synsets(word)) or wn.morphy(word) is not None


def check_one(cands, n_sense, banned):
    """Kiểm tra trong một lớp; cands = [(cụm đã chuẩn hoá, số nghĩa)]. Trả về danh sách lý do."""
    reasons = []
    if len(cands) != N_CANDIDATES:
        reasons.append(f"expected exactly {N_CANDIDATES} phrases, got {len(cands)}")
    seen = set()
    for c, s in cands:
        if not re.fullmatch(r"[a-z][a-z0-9' -]*", c):
            reasons.append(f'"{c}" must be plain English words (letters, spaces, hyphens)')
        else:
            for w in c.split():
                if not in_dictionary(w):
                    reasons.append(f'"{c}": "{w}" is not an English dictionary word; write a compound noun '
                                   f'as separate words (e.g. "school bus", not "schoolbus")')
        nw = len(c.split())
        if not 1 <= nw <= MAX_WORDS:
            reasons.append(f'"{c}" has {nw} words, must have 1 to {MAX_WORDS}')
        k = norm(c)
        if k in seen:
            reasons.append(f'"{c}" is repeated')
        seen.add(k)
        if k in banned:
            reasons.append(f'"{c}" is the class name "{banned[k]}" on its own')
        if not (isinstance(s, int) and 1 <= s <= n_sense):
            reasons.append(f'"{c}" has sense {s}, but the class has senses 1 to {n_sense}')
    want = quotas(n_sense)
    got = collections.Counter(s for _, s in cands)
    if len(cands) == N_CANDIDATES and dict(got) != want:
        reasons.append("phrases per sense must be " + ", ".join(f"sense ({s}) x {k}" for s, k in want.items())
                       + "; got " + ", ".join(f"sense ({s}) x {k}" for s, k in sorted(got.items())))
    return reasons


def validate(text, targets, ctx, accepted):
    """Kiểm tra một phản hồi cho các lớp `targets`.
    accepted: {lớp: [(cụm, nghĩa)]} của các lớp đã đạt ở vòng trước (giữ nguyên).
    Trả về (parsed, raw_items, reasons): parsed {lớp: [(cụm chuẩn hoá, nghĩa)]},
    raw_items {lớp: [cụm như Gemini trả]}, reasons {lớp: [lý do]} (rỗng = đạt)."""
    reasons = {t: [] for t in targets}
    try:
        obj = json.loads(text)
        entries = obj["classes"]
        assert isinstance(entries, list)
    except Exception as e:  # noqa: BLE001 — mọi lỗi cấu trúc đều là "không hợp lệ"
        msg = f'response is not valid JSON of the form {{"classes": [...]}} ({type(e).__name__})'
        return {}, {}, {t: [msg] for t in targets}

    lemmas = ctx["wordnet"].get("lemma", {})
    banned = {k: c["name"] for c in ctx["classes"] for k in name_keys(c["name"], lemmas.get(c["name"]))}
    parsed, raw_items = {}, {}
    for e in entries:
        if not (isinstance(e, dict) and isinstance(e.get("name"), str) and isinstance(e.get("candidates"), list)
                and all(isinstance(x, dict) and isinstance(x.get("phrase"), str) for x in e["candidates"])):
            continue                       # entry hỏng: lớp tương ứng sẽ bị báo "missing"
        name = e["name"]
        if name not in reasons:            # lớp không được hỏi: bỏ qua (có trong log)
            continue
        if name in parsed:
            reasons[name].append("the class appears more than once in the answer")
            continue
        raw_items[name] = [x["phrase"] for x in e["candidates"]]
        parsed[name] = [(clean(x["phrase"]), x.get("sense")) for x in e["candidates"]]
    for t in targets:
        if t not in parsed and not reasons[t]:
            reasons[t].append("the class is missing from the answer")

    for t, cands in parsed.items():
        reasons[t] += check_one(cands, n_senses(ctx, t), banned)

    # trùng giữa các lớp: với lớp đã đạt (giữ nguyên) và giữa các lớp trong cùng phản hồi
    owner = {}
    for k, v in accepted.items():
        for c, _ in v:
            owner.setdefault(norm(c), set()).add(k)
    for t, cands in parsed.items():
        for c in {norm(p) for p, _ in cands}:
            owner.setdefault(c, set()).add(t)
    for t, cands in parsed.items():
        for c, _ in cands:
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
    assert wn.get_version() == WORDNET_VERSION, f"cần WordNet {WORDNET_VERSION}, có {wn.get_version()}"
    assert in_dictionary("trackball") and in_dictionary("heavens") and not in_dictionary("schoolbus")
    assert quotas(1) == {1: 4} and quotas(2) == {1: 2, 2: 2}
    assert quotas(3) == {1: 2, 2: 1, 3: 1} and quotas(4) == {1: 1, 2: 1, 3: 1, 4: 1}
    ctx = {"dataset": "pc59", "wordnet": {"lemma": {"mouse": "mouse", "shelves": "shelf"}},
           "classes": [{"name": "mouse", "definition": ["a rodent", "a computer device"]},
                       {"name": "shelves", "definition": ["a support"]},
                       {"name": "person", "definition": "Includes babies"}],
           "senses": {"mouse": ["mouse.n.01", "mouse.n.04"], "shelves": ["shelf.n.01"], "person": [VOC_SENSE]}}
    names = ["mouse", "shelves", "person"]
    js = lambda d: json.dumps({"classes": [{"name": k, "candidates": [{"phrase": p, "sense": s} for p, s in v]}
                                           for k, v in d.items()]})
    ok = {"mouse": [("Rat", 1), ("field mouse", 1), ("computer mouse", 2), ("trackball", 2)],
          "shelves": [("bookcase", 1), ("rack", 1), ("ledge", 1), ("wall unit", 1)],
          "person": [("man", 1), ("woman", 1), ("child", 1), ("pedestrian", 1)]}
    p, raw, r = validate(js(ok), names, ctx, {})
    assert all(v == [] for v in r.values()) and p["mouse"][0] == ("rat", 1) and raw["mouse"][0] == "Rat", r
    bad = dict(ok, mouse=[("rat", 1), ("mice", 1), ("vole", 1), ("touchpad", 2)],      # 3+1 thay vì 2+2
               shelves=[("shelf", 1), ("very tall wooden rack", 1), ("rack", 1), ("rack", 1)],
               person=[("man", 1), ("woman", 2), ("child", 1), ("trackball", 1)])
    _, _, r = validate(js(bad), names, ctx, {})
    assert any("per sense" in x for x in r["mouse"]), r
    assert any("class name" in x for x in r["shelves"]), r                             # dạng gốc WordNet bị cấm
    assert any("4 words" in x for x in r["shelves"]) and any("repeated" in x for x in r["shelves"]), r
    assert any("senses 1 to 1" in x for x in r["person"]), r
    _, _, r = validate(js({"person": [("man", 1), ("woman", 1), ("child", 1), ("rat", 1)]}), ["person"], ctx,
                       {"mouse": [("rat", 1), ("vole", 1), ("computer mouse", 2), ("trackball", 2)]})
    assert any('class "mouse"' in x for x in r["person"]), r                           # trùng lớp đã đạt
    _, _, r = validate(js({"person": [("people", 1), ("school bus", 1), ("girl", 1), ("boy", 1)]}), ["person"], ctx, {})
    assert r["person"] == [], r                                                        # 2 từ được phép
    _, _, r = validate(js({"person": [("people", 1), ("big school bus", 1), ("girl", 1), ("boy", 1)]}), ["person"],
                       ctx, {})
    assert any("3 words" in x for x in r["person"]), r                                 # 3 từ bị loại
    _, _, r = validate(js({"person": [("people", 1), ("schoolbus", 1), ("girl", 1), ("boy", 1)]}), ["person"], ctx, {})
    assert len(r["person"]) == 1 and "not an English dictionary word" in r["person"][0], r  # từ dính liền bị loại
    _, _, r = validate("not json", ["person"], ctx, {})
    assert "not valid JSON" in r["person"][0], r
    pr = build_prompt(ctx, ["mouse"], {"person": ok["person"]}, {"mouse": (["a"], ["bad"])})
    assert "correction round" in pr and '"mouse": ["a"] -> bad' in pr
    assert '- "mouse": sense (1) x 2, sense (2) x 2' in pr and "    (2) a computer device" in pr
    assert '"person" (VOC guideline): (1) Includes babies' in pr


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--context", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--show-prompt", action="store_true", help="chỉ in prompt vòng đầu, không gọi API")
    args = ap.parse_args()
    for stream in (sys.stdout, sys.stderr):                      # console Windows (cp1258)
        stream.reconfigure(encoding="utf-8", errors="replace")

    self_test()
    ctx, ctx_sha = load_context(args.context)
    all_names = [c["name"] for c in ctx["classes"]]
    if args.show_prompt:
        print(build_prompt(ctx, all_names))
        return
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

    started = datetime.datetime.now().astimezone().isoformat(timespec="seconds")
    print(f"dataset={ds}  model={MODEL_ID}  {len(all_names)} lớp, 1 lần gọi cho mọi lớp")

    accepted, accepted_raw, accepted_round = {}, {}, {}
    targets, rejected = list(all_names), None
    rounds = []
    for rnd in range(MAX_RETRIES + 1):
        prompt = build_prompt(ctx, targets, accepted, rejected)
        schema = response_schema(targets)
        r = call_gemini(client, prompt, schema)
        parsed, raw_items, reasons = validate(r["text"], targets, ctx, accepted)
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
        rejected = {t: ([[p, s] for p, s in parsed[t]] if t in parsed else None, reasons[t]) for t in failed}
    n_calls = len(rounds)

    if len(accepted) != len(all_names):
        _write_json(log_path, _log(ctx, args, ctx_sha, started, rounds, done=False))
        sys.exit(f"[DỪNG] {sorted(set(all_names) - set(accepted))} không đạt sau {MAX_RETRIES} lần gọi lại. "
                 f"Log ở {log_path}; candidates không được ghi.")

    # kiểm tra cuối trên toàn bộ kết quả
    flat = [norm(p) for n in all_names for p, _ in accepted[n]]
    assert len(flat) == len(set(flat)) == N_CANDIDATES * len(all_names), "ứng viên trùng giữa các lớp"
    lemmas = ctx["wordnet"].get("lemma", {})
    assert not set(flat) & {k for n in all_names for k in name_keys(n, lemmas.get(n))}, "có ứng viên trùng tên lớp"
    assert all(1 <= len(p.split()) <= MAX_WORDS for n in all_names for p, _ in accepted[n])
    assert all(dict(collections.Counter(s for _, s in accepted[n])) == quotas(n_senses(ctx, n)) for n in all_names)

    results = []
    for c in ctx["classes"]:
        n = c["name"]
        idx = [s for _, s in accepted[n]]
        results.append({"name": n, "definition": c["definition"],
                        "candidates": [p for p, _ in accepted[n]],
                        "senses": [ctx["senses"][n][s - 1] for s in idx], "sense_index": idx,
                        "raw_candidates": accepted_raw[n], "accepted_round": accepted_round[n]})
    cand_obj = {
        "dataset": ds, "source": ctx["source"], "model": MODEL_ID,
        "created": started, "context_file": args.context.name, "context_sha256": ctx_sha,
        "n_candidates": N_CANDIDATES, "max_words": MAX_WORDS, "n_api_calls": n_calls,
        "sense_quota_rule": "4 phrases split evenly over the listed senses, each >= 1, earlier senses get the extra",
        "generation": GENERATION, "word_check": f"every word in WordNet {WORDNET_VERSION}",
        "classes": results,
    }
    _write_json(out, cand_obj)
    _write_json(log_path, _log(ctx, args, ctx_sha, started, rounds, done=True))
    for x in results:
        pairs = ", ".join(f"{p} [{s}]" for p, s in zip(x["candidates"], x["senses"]))
        print(f"  {x['name']:<12s} -> {pairs}" + (f"  (vòng {x['accepted_round']})" if x["accepted_round"] else ""))
    nw = collections.Counter(len(p.split()) for x in results for p in x["candidates"])
    print(f"xong: {out} ({len(results)} lớp × {N_CANDIDATES}), {log_path}; số lần gọi API: {n_calls}; "
          f"số từ: {dict(sorted(nw.items()))}")


def _log(ctx, args, ctx_sha, started, rounds, done):
    return {
        "dataset": ctx["dataset"], "model": MODEL_ID, "started": started,
        "finished": datetime.datetime.now().astimezone().isoformat(timespec="seconds"),
        "completed": done, "context_file": args.context.name, "context_sha256": ctx_sha,
        "generation_params": GEN_PARAMS, "thinking_config": "default (not set)",
        "n_candidates": N_CANDIDATES, "max_words": MAX_WORDS, "max_retries": MAX_RETRIES, "generation": GENERATION,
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
