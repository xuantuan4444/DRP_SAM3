"""Bước 2 PC-59 (phần 1/2): sinh context_pc59.json = tên + định nghĩa của 59 lớp, cho generate_prompt_pc59.py.

Chạy trên máy local (không cần GPU / dữ liệu Kaggle, không gọi API):
    pip install nltk
    python -c "import nltk; nltk.download('wordnet')"
    python build_context_pc59.py --out context_pc59.json

Quy tắc (chốt 21–22/11, thuc_hien.md bước 8):
  - lớp có tên trùng một lớp VOC 2012 (19 lớp): định nghĩa = guideline VOC, chép nguyên văn từ
    context_voc2012.json. `table` của PC-59 KHÔNG phải `diningtable` của VOC (VOC tính cả đồ trên bàn là bàn,
    PC-59 tách food / plate / cup ...), nên dùng WordNet;
  - 40 lớp còn lại: WordNet 3.0 (nltk). Tên lớp đưa về dạng gốc danh từ bằng wn.morphy (shelves -> shelf);
    lấy mọi nghĩa danh từ theo thứ tự WordNet (xếp theo tần suất dùng), giữ nghĩa là vật thể vật lý (tổ tiên
    có physical_entity.n.01) và không phải người (tổ tiên không có person.n.01; PC-59 có lớp person riêng),
    rồi chỉ lấy tối đa MAX_SENSES = 4 nghĩa đầu tiên (chốt (i-a) 23/11: 4 ứng viên mỗi lớp chia cho các nghĩa,
    mỗi nghĩa >= 1); `definition` = DANH SÁCH gloss WordNet nguyên văn của các nghĩa được giữ, theo thứ tự
    WordNet, không thêm chữ nào khác; synset ID tương ứng (cùng thứ tự) nằm ở `senses[<lớp>]`;
  - không dùng số liệu train / val nào; không chọn nghĩa bằng tay;
  - không ghi đè file đã có.
Output: --out (context_pc59.json, schema {dataset, source, note, classes: [{name, definition}], senses, ...};
definition là chuỗi guideline với lớp VOC, danh sách gloss với lớp WordNet) và bảng duyệt <out>_review.md cạnh nó.
"""
import argparse
import datetime
import hashlib
import json
import os
import sys
from pathlib import Path

import nltk
from nltk.corpus import wordnet as wn

PC59_CLASSES = ["aeroplane", "bag", "bed", "bedclothes", "bench", "bicycle", "bird", "boat", "book", "bottle",
                "building", "bus", "cabinet", "car", "cat", "ceiling", "chair", "cloth", "computer", "cow", "cup",
                "curtain", "dog", "door", "fence", "floor", "flower", "food", "grass", "ground", "horse",
                "keyboard", "light", "motorbike", "mountain", "mouse", "person", "plate", "platform",
                "pottedplant", "road", "rock", "sheep", "shelves", "sidewalk", "sign", "sky", "snow", "sofa",
                "table", "track", "train", "tree", "truck", "tvmonitor", "wall", "water", "window", "wood"]
assert len(PC59_CLASSES) == 59 and PC59_CLASSES == sorted(PC59_CLASSES)

WORDNET_VERSION = "3.0"
PHYSICAL = "physical_entity.n.01"
PERSON = "person.n.01"
MAX_SENSES = 4                       # = số ứng viên mỗi lớp (chốt (i-a) 23/11)
VOC_SOURCE = "PASCAL VOC2012 Annotation Guidelines (verbatim, via context_voc2012.json)"


def ancestors(s):
    """s và mọi tổ tiên của nó (hypernym + instance hypernym)."""
    return {s} | set(s.closure(lambda x: x.hypernyms() + x.instance_hypernyms()))


def wordnet_senses(name):
    """Trả về (lemma, giữ [(id, gloss)], bỏ [(id, gloss, lý do)]); giữ tối đa MAX_SENSES nghĩa đầu."""
    lemma = wn.morphy(name, wn.NOUN)
    assert lemma, f"WordNet không có danh từ cho '{name}'"
    phys, person = wn.synset(PHYSICAL), wn.synset(PERSON)
    keep, drop = [], []
    for s in wn.synsets(lemma, pos=wn.NOUN):
        a = ancestors(s)
        if phys not in a:
            drop.append((s.name(), s.definition(), "not a physical entity"))
        elif person in a:
            drop.append((s.name(), s.definition(), "a person (PC-59 has a person class)"))
        elif len(keep) >= MAX_SENSES:
            drop.append((s.name(), s.definition(), f"physical, but after the first {MAX_SENSES} physical senses"))
        else:
            keep.append((s.name(), s.definition()))
    return lemma, keep, drop


def wordnet_definition(keep):
    """Chỉ các gloss nguyên văn, theo thứ tự WordNet (synset ID để riêng ở `senses`)."""
    return [gloss for _, gloss in keep]


def self_test():
    lemma, keep, drop = wordnet_senses("mouse")
    ids = [k[0] for k in keep]
    assert lemma == "mouse" and ids == ["mouse.n.01", "mouse.n.04"], ids          # rodent + computer mouse
    assert {d[0]: d[2] for d in drop}["mouse.n.03"].startswith("a person"), drop  # timid person
    assert wordnet_senses("shelves")[0] == "shelf"
    assert "table.n.02" in [k[0] for k in wordnet_senses("table")[1]]              # furniture
    assert "table.n.01" not in [k[0] for k in wordnet_senses("table")[1]]          # data table (abstract)
    lp, kp, dp = wordnet_senses("plate")                                          # 14 physical senses -> first 4
    assert [k[0] for k in kp] == ["home_plate.n.01", "plate.n.02", "plate.n.03", "plate.n.04"], kp
    assert sum("after the first" in x[2] for x in dp) == 10, dp
    assert all(len(wordnet_senses(c)[1]) <= MAX_SENSES for c in ("bed", "floor", "wall", "window", "ground"))
    d = wordnet_definition(keep)
    assert d == [wn.synset("mouse.n.01").definition(), wn.synset("mouse.n.04").definition()], d


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--voc-context", type=Path, default=Path(__file__).resolve().parent / "context_voc2012.json")
    args = ap.parse_args()
    for stream in (sys.stdout, sys.stderr):                      # console Windows (cp1258)
        stream.reconfigure(encoding="utf-8", errors="replace")

    assert wn.get_version() == WORDNET_VERSION, f"cần WordNet {WORDNET_VERSION}, có {wn.get_version()}"
    self_test()
    review_path = args.out.with_name(args.out.stem + "_review.md")
    for p in (args.out, review_path):
        if p.exists():
            sys.exit(f"[DỪNG] {p} đã tồn tại. Context không được sinh lại sau khi đã dùng; "
                     f"xoá file thủ công nếu chắc chắn muốn chạy lại.")

    voc_raw = args.voc_context.read_bytes()
    voc = {c["name"]: c["definition"] for c in json.loads(voc_raw.decode("utf-8"))["classes"]}
    voc_names = [c for c in PC59_CLASSES if c in voc]
    assert len(voc_names) == 19 and "table" not in voc_names, voc_names

    classes, senses, lemmas, review = [], {}, {}, []
    for c in PC59_CLASSES:
        if c in voc:
            classes.append({"name": c, "definition": voc[c]})
            senses[c] = ["voc_guideline"]
            review.append((c, "VOC", "", [("voc_guideline", voc[c])], []))
            continue
        lemma, keep, drop = wordnet_senses(c)
        assert keep, f"'{c}': không còn nghĩa vật lý nào"
        classes.append({"name": c, "definition": wordnet_definition(keep)})
        senses[c], lemmas[c] = [k[0] for k in keep], lemma
        review.append((c, "WordNet", lemma, keep, drop))

    n_wn = len(PC59_CLASSES) - len(voc_names)
    hist = {}
    for c in lemmas:
        hist[len(senses[c])] = hist.get(len(senses[c]), 0) + 1
    created = datetime.datetime.now().astimezone().isoformat(timespec="seconds")
    ctx = {
        "dataset": "pc59",
        "source": f"{VOC_SOURCE} for the {len(voc_names)} classes whose name is a VOC 2012 class; "
                  f"WordNet {WORDNET_VERSION} (Princeton, via nltk {nltk.__version__}) for the other {n_wn} classes",
        "note": ("PASCAL-Context publishes no class definitions. VOC-named classes use the VOC guideline verbatim "
                 "('table' is not VOC 'diningtable', which counts objects on the table as table; PC-59 labels them "
                 "separately, so 'table' uses WordNet). Other classes: name -> noun base form (wn.morphy; "
                 "shelves -> shelf); WordNet noun senses are scanned in WordNet order (most frequent first) and a "
                 f"sense is kept if it is a physical entity ({PHYSICAL} among its ancestors) and not a person "
                 f"({PERSON} not among its ancestors), up to the first {MAX_SENSES} such senses (= the number of "
                 "candidates per class, each sense gets at least one); 'definition' is the list of the verbatim glosses "
                 "of the kept senses in WordNet order, and senses[<class>] gives their synset ids in the same order "
                 "(VOC classes: the guideline string, senses = ['voc_guideline']). No sense is chosen by hand; no train or val statistics are used."),
        "classes": classes,
        "senses": senses,
        "wordnet": {"version": WORDNET_VERSION, "nltk": nltk.__version__, "lemma": lemmas,
                    "filter": {"keep_if_ancestor": PHYSICAL, "drop_if_ancestor": PERSON,
                               "max_senses": MAX_SENSES, "order": "WordNet sense order"},
                    "n_senses_hist": {str(k): hist[k] for k in sorted(hist)}},
        "voc_context_file": args.voc_context.name,
        "voc_context_sha256": hashlib.sha256(voc_raw).hexdigest(),
        "created": created,
    }
    _write_json(args.out, ctx)

    lines = [f"# Bảng duyệt {args.out.name}", "",
             f"Tạo {created}. WordNet {WORDNET_VERSION}, nltk {nltk.__version__}. "
             f"{len(voc_names)} lớp VOC (guideline), {n_wn} lớp WordNet.", "",
             f"Số nghĩa được giữ (lớp WordNet; nghĩa vật lý, không phải người, tối đa {MAX_SENSES} nghĩa đầu): "
             + ", ".join(f"{k} nghĩa: {hist[k]} lớp" for k in sorted(hist)), "",
             "| # | lớp | nguồn | tra WordNet | giữ | bỏ |", "|---|---|---|---|---|---|"]
    for i, (c, src, lemma, keep, drop) in enumerate(review, start=1):
        kept = "<br>".join(f"**{sid}**: {g}" for sid, g in keep)
        dropped = "<br>".join(f"{sid} ({why}): {g}" for sid, g, why in drop) or "—"
        lines.append(f"| {i} | {c} | {src} | {lemma or '—'} | {kept} | {dropped} |")
    review_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    for c, src, lemma, keep, drop in review:
        print(f"  {c:<12s} {src:<8s} {lemma:<11s} giữ {len(keep)}, bỏ {len(drop)}")
    print(f"xong: {args.out}, {review_path}; số nghĩa vật lý: {ctx['wordnet']['n_senses_hist']}")


def _write_json(path, obj):
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=1)
        f.write("\n")
    os.replace(tmp, path)


if __name__ == "__main__":
    main()
