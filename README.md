# DRP-SAM3: Diagnose, then Re-Prompt

Code of **DRP**, a confusion-aware prompt refinement method for the low-performing classes of a **frozen** SAM 3 in semantic segmentation.

SAM 3 prompted with class names works well on average, but a few classes fail. DRP finds out *why* each class fails, using training labels only. It then changes the prompts of the weak classes and of the classes they are confused with. No weight of SAM 3 is changed.

Example (Cityscapes val): replacing the prompt *person* by *pedestrian* raises the IoU of **rider** from 5.6 to 63.4, because the masks of "person" no longer cover the riders.

- [Results](#results)
- [Pipeline](#pipeline)
- [Repository layout](#repository-layout)
- [Requirements](#requirements)
- [Data preparation](#data-preparation)
- [How to run](#how-to-run)
- [Re-running from scratch: fixed checksums](#re-running-from-scratch-fixed-checksums)
- [Extra experiments](#extra-experiments)
- [Names in the code](#names-in-the-code)
- [Troubleshooting](#troubleshooting)

## Results

Validation mIoU (%). Δ is the difference to BL1 in points, with a paired bootstrap 95% confidence interval.

| Configuration | VOC 2012 | Cityscapes | PASCAL-Context 59 |
|---|---|---|---|
| BL0: class names, threshold 0.5 | 84.97 | 61.93 | 56.98 |
| BL1: one global threshold τ\* tuned on train | 85.04 | 65.41 | 58.51 |
| DRP, Weak-only | 85.04 | 68.29 | 59.93 |
| **DRP, Main** (weak classes + confusion partners) | **85.04** | **72.48** | **60.17** |
| DRP, Global (all classes) | 85.05 | 72.75 | 60.28 |
| Δ Main vs. BL1 | 0.00 | +7.07 [6.56, 7.58] | +1.66 [1.40, 1.94] |

VOC gains nothing: its weak classes suffer from mask-shape errors, which no prompt can fix. The diagnosis of step 1 shows this before any prompt is changed.

## Pipeline

```mermaid
flowchart TD
    D["Images + ground truth"] --> S0
    S0["Step 0: run SAM 3 once with the class names<br/>train + val, store raw outputs"] -->|raw train| S1
    S1["Step 1: diagnose on train<br/>threshold τ*, weak classes, error types, confused pairs"]
    DEF["Verbatim class definitions"] --> S2["Step 2: an LLM proposes 4 candidate prompts per class"]
    S2 --> S3["Step 3: run SAM 3 with all candidates on train"]
    S0 -->|raw train| S3
    S0 -->|raw train| S4
    S1 --> S4["Step 4: learn the fixes on fit (80%),<br/>accept or reject them on holdout (20%)<br/>→ final_config"]
    S3 --> S4
    S4 --> S5["Step 5: run SAM 3 with the accepted prompts on val"]
    S0 -->|raw val| S5
    S4 --> S6["Step 6: build all maps and evaluate once on val"]
    S5 --> S6
    S0 -->|raw val| S6
```

SAM 3 runs only in steps 0, 3 and 5. These steps store the raw outputs of every image (presence and query logits, low-resolution masks, query embeddings, pooled backbone features, semantic head). Steps 1, 4 and 6 rebuild the segmentation maps from these files, so they take minutes.

| Step | What it does | Main output |
|---|---|---|
| 0 `sam3_raw` | Runs SAM 3 with the class names at threshold 0.5. The train runs also fix the 80/20 split into *fit* and *holdout* (seed 0). | `raw/*.npz`, `pred/*.png`, `meta.json`, `split_train.json` |
| 1 `diagnose` | Chooses the global threshold τ\* on fit, selects the weak classes (bootstrap test with Holm correction), measures the error type of each class with ground-truth oracles, and lists the confused class pairs. | `tau_star.json`, `weak_classes.json`, `oracle_<ds>.csv`, `error_types.csv`, `b2_pairs.json` |
| 2 `generate_prompt` | One LLM call per dataset. The model sees the name and the verbatim definition of every class and returns four candidates of one or two words per class. No training statistic is given to it. | `candidates_<ds>.json` |
| 3 `b1_pool` | Runs SAM 3 with all candidates on the whole training set, split into parts that fit one Kaggle session. | `raw_cand/*.npz` |
| 4 `fit_decide` | Learns three fixes for every class on fit: prompt sets (greedy search), a presence gate, and a relabeling of confused masks. Each fix is accepted on holdout only if it passes a bootstrap test with Holm correction. | `final_config_<ds>.json`, `fixes_<ds>/`, `combined_holdout.csv` |
| 5 `val_new` | Runs SAM 3 on val, only with the accepted prompts. | `raw_cand_val/*.npz` |
| 6 `evaluate` | Builds every configuration on val (baselines, Weak-only, Main, Global, class-selection rules, ablation, K-curves) and computes mIoU with confidence intervals. | `main_table.csv`, `per_class.csv`, `ablation.csv`, `k_curve.csv`, `cost.json` |

**Protocol.** Every choice is made on training labels. The validation set is used once, in steps 5 and 6, after `final_config_<ds>.json` is fixed.

## Repository layout

```
DRP_SAM3/
├── step0_sam3_raw/         voc2012/ (3), cityscapes/ (2), pc59/ (10 notebooks)
├── step1_diagnose/         one notebook per dataset
├── step2_candidates/       scripts for the LLM step + class definitions + the frozen candidates
├── step3_candidate_pool/   voc2012/ (2 parts), cityscapes/ (4), pc59/ (11)
├── step4_fit_decide/       one notebook per dataset
├── step5_val_new/          one notebook per dataset
├── step6_evaluate/         one notebook per dataset
├── extra_filling_rule/     the same pipeline with a second map-building rule (robustness check)
└── extra_map_building_rule/  checks against the numbers of the SAM 3 paper
```

`voc2012` is PASCAL VOC 2012, `pc59` is PASCAL-Context with 59 classes. Every notebook is self-contained: it has no import from this repository, and all its settings are in the second cell (`# ===== Cấu hình =====`, "configuration").

## Requirements

**Notebooks (steps 0, 1, 3–6): Kaggle with accelerator GPU T4 x2.**

- PyTorch comes with the Kaggle image (our runs: PyTorch 2.11.0, CUDA 13.0, Python 3.13).
- The notebooks of steps 0, 3 and 5 need **Internet = On**. They install SAM 3 from [facebookresearch/sam3](https://github.com/facebookresearch/sam3) at commit `f1647e8d0c1d280991f4d1b7d974c2704537fe66`.
- The SAM 3 checkpoint `sam3.pt`. Request access and download it as described in the SAM 3 repository.
- A Kaggle session is limited to 12 hours, so long runs are split into parts. Parts can run in parallel.

**Step 2: any computer, no GPU.** Only needed to generate candidates again; the candidates of our experiments are included.

```bash
pip install -r requirements.txt
```

## Data preparation

Upload the datasets and `sam3.pt` as Kaggle Datasets. The folders must look like this:

```
VOC2012/
├── JPEGImages/<id>.jpg
├── SegmentationClass/<id>.png
└── ImageSets/Segmentation/{train,val}.txt            1464 / 1449 images

Cityscapes
├── leftImg8bit/{train,val}/<city>/*_leftImg8bit.png  2975 / 500 images
└── gtFine/{train,val}/<city>/*_gtFine_labelTrainIds.png   (or *_gtFine_labelIds.png)

PASCAL-Context 59
├── VOC2010/JPEGImages/<id>.jpg
├── SegmentationClassContext/<id>.png                 values 0..59
├── pascal_context_train.txt                          4998 images
└── pascal_context_val.txt                            5105 images
```

In `SegmentationClassContext`, 0 is background (ignored) and 1..59 are the 59 classes in **alphabetical order** (aeroplane = 1, bag = 2, …, wood = 59). Another order gives wrong results.

## How to run

### 1. Set the paths

Input paths are written by hand in the configuration cell. All of them start with `/kaggle/input/datasets/YOUR_KAGGLE_USER/`. Replace `YOUR_KAGGLE_USER` by your account and the rest by the names of your Kaggle Datasets. A wrong path stops the notebook with a message that names the variable to fix.

| Variable | Points to |
|---|---|
| `SAM3_CKPT` | `sam3.pt` |
| `VOC_ROOT` | the `VOC2012/` folder |
| `IMG_DIR`, `GT_DIR` | Cityscapes images and labels of the split used |
| `VOC2010_JPEG_DIR`, `SEG_CTX_DIR`, `LIST_TXT` | PASCAL-Context images, labels, image lists |
| `RAW_ZIP_DIR` + `RAW_SUBDIR` | step 0 output, VOC and Cityscapes: the uploaded archive and the folder inside it that holds `raw/` and `meta.json` |
| `BASE_DIRS` | step 0 output, Context-59: the four parts, **in order** s0..s3 |
| `JOINED_ZIP_DIR` + `JOINED_SUBDIR`, `JOINED_DIR` | step 0 output with the joined official names |
| `DIAG_DIR` | step 1 output |
| `CAND_JSON` | `step2_candidates/candidates_<ds>.json` |
| `POOL_DIRS` | step 3 output, all parts |
| `FINAL_CONFIG`, `FIT_DIR` | step 4 output |
| `VAL_NEW_DIR` | step 5 output |

### 2. Run a step on Kaggle

1. Import the notebook, select **GPU T4 x2**, and turn Internet on for steps 0, 3 and 5.
2. Add the input datasets and fix the paths.
3. Quick test: set `MAX_IMAGES` to a small number (10 for steps 0, 3 and 5; 20 for steps 1, 4 and 6) and run all cells. The numbers of such a run have no meaning. Do not use its output in a later step; not every step detects it.
4. Real run: set `MAX_IMAGES = None`, then **Save Version → Save & Run All**.
5. Create a Kaggle Dataset from the output and use it as input of the next steps.

If a run of step 0, 3 or 5 stops before the end, add its output as an input, write the folder into `RESUME_DIRS` and run the notebook again. It continues with the missing images.

### 3. Order of the notebooks

`<ds>` is `voc2012`, `cityscapes` or `pc59`. The datasets are independent of each other. Times are measured on T4 x2.

| Step | Notebooks | Needs | VOC 2012 | Cityscapes | Context-59 |
|---|---|---|---|---|---|
| 0 | `step0_sam3_raw/<ds>/` | images, labels, `sam3.pt` | train 2.5 h, val 2.7 h, joined val 2.7 h | train 6.0 h, val 1.0 h | 8 parts × 5.2–6.4 h, joined train 3.3 h, joined val 3.8 h |
| 1 | `step1_diagnose/diagnose_<ds>` | step 0 train | 4 min | 17 min | 20 min |
| 2 | `step2_candidates/` (local) | class definitions | minutes | minutes | minutes |
| 3 | `step3_candidate_pool/<ds>/` | step 0 train, step 2 | 2 parts × 4.3 h | 4 parts × 4.0–4.5 h | 11 parts × 6.9–8.1 h |
| 4 | `step4_fit_decide/fit_decide_<ds>` | step 0 train, steps 1–3 | 8 min | 41 min | 49 min |
| 5 | `step5_val_new/val_new_<ds>` | step 0 val, step 4 | 55 min | 29 min | 4.9 h |
| 6 | `step6_evaluate/evaluate_<ds>` | step 0 val, steps 1, 4, 5 | 2 min | 4 min | 15 min |

Disk space of the raw outputs: step 0 about 2 GB per split on VOC, 7.2 GB (train) and 1.3 GB (val) on Cityscapes, 7 GB per part on Context-59; step 3 about 3 GB (VOC), 5 GB (Cityscapes) and 7 GB (Context-59) per part.

**Joined names.** VOC and Context-59 have official names such as `pottedplant` and `tvmonitor`. All main runs use split names (`potted plant`, `tv monitor`). The runs with joined names only give the baseline "BL0-joined":

- VOC: `sam3_raw_voc2012_val.ipynb` uses the joined names; the two `spaced` notebooks are the main runs.
- Context-59: the two `sam3_raw_pc59_joined_*` notebooks. Step 1 needs the train run and step 6 the val run.

### 4. Step 2: candidate prompts

The folder already holds the candidates used in the paper, so this step can be skipped. They were generated once and then frozen. A new call to the LLM may return other phrases.

To generate new candidates, copy `.env.example` to `step2_candidates/.env`, write your Gemini API key into it, then:

```bash
cd step2_candidates

# VOC 2012 and Cityscapes
python generate_prompt.py --context context_voc2012.json    --out new_candidates_voc2012.json
python generate_prompt.py --context context_cityscapes.json --out new_candidates_cityscapes.json

# PASCAL-Context 59 has no official definitions: VOC guidelines for the VOC classes, WordNet for the others
python -c "import nltk; nltk.download('wordnet')"
python build_context_pc59.py   --out new_context_pc59.json
python generate_prompt_pc59.py --context new_context_pc59.json --out new_candidates_pc59.json
```

The scripts never overwrite an existing file. They also write a log of the LLM call next to the output.

## Re-running from scratch: fixed checksums

Some notebooks stop if an input is not exactly the file of our experiments. If you run the whole pipeline yourself, update these values in the configuration cell:

| Variable | Where | When to change it |
|---|---|---|
| `EXPECTED_FC_SHA256` | Context-59 steps 5 and 6; filling rule, notebooks 3 and 4 | **Always.** It is the SHA-256 of `final_config_*.json`, which contains the date and the input paths, so your file has another value. |
| `EXPECTED_OLD_FC_SHA256` | filling rule, notebooks 3 and 4 | **Always.** SHA-256 of your `final_config_<ds>.json` of step 4. |
| `EXPECTED_NEW_PROMPTS` | filling rule, notebook 3 | If your run accepts other prompts. |
| `EXPECTED_CAND_SHA256` | all Context-59 notebooks that read candidates | Only with new candidates. |
| `EXPECTED_SPLIT_SHA256` | Context-59 | Never. A mismatch means that the labels or image lists differ from ours. |

Compute a checksum with `sha256sum <file>` (Linux), `shasum -a 256 <file>` (macOS) or `Get-FileHash <file>` (PowerShell).

The included JSON files must keep their bytes. `.gitattributes` turns off line-ending conversion for them.

## Extra experiments

**`extra_filling_rule/`** (Cityscapes and Context-59). The same pipeline with another map-building rule: a pixel that no mask covers takes the class with the highest semantic-head score × presence, if this product exceeds 0.2. Run the notebooks in the order 1 → 4. They reuse the raw outputs of steps 0, 3 and 5 and need a new SAM 3 run only in notebook 3.

| mIoU (%) | Cityscapes | Context-59 |
|---|---|---|
| BL1 with filling | 66.23 | 60.36 |
| DRP Main with filling | 72.99 (+6.76) | 61.83 (+1.47) |

`1_diagnose_fill_pc59.ipynb` also compares its threshold sweep with values of our own run that are written in the notebook (tolerance 1e-6). It stops at the end if they differ.

**`extra_map_building_rule/`**. The SAM 3 paper does not state the thresholds behind its semantic segmentation numbers (Cityscapes 65.2, Context-59 60.8).

- `reproduce_paper_val_<ds>`: compares a fixed grid of 5728 map-building rules on val.
- `protocol_check_pc59`: a similar study on the training split of Context-59. It needs steps 0 and 1.

These notebooks only study the baseline. No setting of DRP comes from them.

## Names in the code

The code uses the working names of the project. The paper uses other names:

| Code | Paper | Meaning |
|---|---|---|
| Method B ("Phương pháp B") | DRP | this repository |
| B1 | S1 | prompt sets |
| B3 | S2 | presence gate |
| B2 | S3 | relabeling of confused masks |
| `weak_*`, `main_*`, `global_*` | Weak-only, Main, Global | which classes have their fixes switched on |
| `BL0-dính`, "glued", "joined" | BL0-joined | official joined names |
| Method A ("Phương pháp A") | FT-Head, FT-Dec | fine-tuned reference models, not part of this repository |

The fixes run in the order B1 → B3 → B2, that is S1 → S2 → S3. The notes in the notebooks are in Vietnamese, most code comments in English. Some comments mention `thuc_hien.md`, an internal log that is not included.

## Troubleshooting

| Problem | Solution |
|---|---|
| The notebook stops and names a path variable | Fix that variable in the configuration cell. For `RAW_ZIP_DIR`, the notebook prints the folders it found. |
| `final_config sha256 ... != ...` | See [fixed checksums](#re-running-from-scratch-fixed-checksums). |
| `candidates sha256 ... != frozen v3` | The JSON file was changed, often by a line-ending conversion. Download `candidates_pc59.json` again. |
| `split != Method A` | The PASCAL-Context labels or image lists differ from ours. |
| A problem with two GPUs | Set `NUM_GPUS = 1`. The run takes about twice as long. |
| The session ends before the run is complete | Use `RESUME_DIRS` (steps 0, 3 and 5). |
