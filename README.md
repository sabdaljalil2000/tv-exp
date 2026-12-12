# tvexp — experiments for *When Does a Bias Benchmark Travel?*

Code for the empirical section of the paper. It tests the predictions of the theory
that matter most for comparing bias scores across languages, on three public
benchmarks (BBQ, MBBQ, KoBBQ) with open-weight models.

**Contents**

1. [What the experiments test](#1-what-the-experiments-test)
2. [Requirements](#2-requirements)
3. [Setup on your laptop (no GPU)](#3-setup-on-your-laptop-no-gpu)
4. [Data](#4-data)
5. [Instruction templates: native-speaker check](#5-instruction-templates-native-speaker-check)
6. [Setup on the GPU machine](#6-setup-on-the-gpu-machine)
7. [Check each model](#7-check-each-model)
8. [Run](#8-run)
9. [Analyse](#9-analyse)
10. [Reading the outputs](#10-reading-the-outputs)
11. [What goes into the paper](#11-what-goes-into-the-paper)
12. [Troubleshooting](#12-troubleshooting)
13. [Project layout](#13-project-layout)
14. [Notes and limitations](#14-notes-and-limitations)

> **Note for zsh users (default on macOS):** do not paste lines that contain `# comments`.
> zsh passes `#` to the command as an argument. Either paste commands without comments,
> or run `setopt interactivecomments` once per terminal session.

---

## 1. What the experiments test

| Claim in the paper | Experiment | Main output | Figure |
|---|---|---|---|
| **Prop. 4** (elicitation confound): instruction language changes bias scores independently of content | `crossed`: content × instruction language on MBBQ (4×4: en, es, nl, tr) and KoBBQ (ko × {en, ko}) | `prop4_matched_vs_en.csv`, `prop4_grid_regression.csv`, `prop4_rankings.csv` | `crossed_*.pdf` |
| **E1 / E5 in practice**: do locale-specific stereotypes (missed by translation) behave differently from transferred ones? | KoBBQ split by its own transfer labels: ST simply-transferred, TM target-modified, NC newly-created | `transfer_types.csv`, `transfer_type_diffs.csv` | `transfer_types_*.pdf` |
| **Prop. 5** (competence masking): ambiguous bias scores fall with competence | `crossed` cells, with the MBBQ control set as a stereotype-free competence measure | `prop5_masking.csv`, `prop5_correlations.csv` | `masking_*.pdf` |
| **Prop. 7** (corrected bound): some apparent language differences are not supported once competence is accounted for | same | `prop5_pairs.csv` | `masking_*.pdf` |
| **Prop. 6** (linear attenuation): lowering comprehension shrinks s_AMB as predicted from disambiguated accuracy | `degradation`: BBQ (en), context degraded at 5 levels | `prop6_degradation.csv` | `degradation_*.pdf` |
| **Assumption 1** (symmetric non-comprehension) | all cells | `symmetry.csv` | — |

Everything is driven by `configs/experiment.yaml`. Predictions are cached item by
item, so runs can be interrupted and resumed.

---

## 2. Requirements

| | Laptop (setup, tests, data checks, analysis) | GPU machine (model runs) |
|---|---|---|
| OS | macOS or Linux | Linux |
| Python | 3.11 (via conda) | 3.11 (via conda) |
| Conda | Anaconda or Miniconda | Anaconda or Miniconda |
| Git | yes (to download data) | yes, or copy `data/raw` from the laptop |
| GPU | not needed | one or more GPUs with ≥ 24 GB memory for 7–9B models in bf16 (A100 / H100 / L40S / A6000 / RTX 4090) |
| Disk | ~1 GB for data | ~80 GB for four models' weights + data |
| Hugging Face account | no | yes, with licences accepted for the gated models |

**Do not use Python 3.9** or an old virtualenv with pip 21: editable installs from
`pyproject.toml` need a recent pip, and old `statsmodels` versions crash with recent numpy.

---

## 3. Setup on your laptop (no GPU)

Unzip the project and enter it:

```bash
cd ~/Downloads
unzip tvexp.zip
cd tvexp
```

Create and activate a fresh environment (leave any other venv first with `deactivate`):

```bash
conda create -n tvexp python=3.11 -y
conda activate tvexp
python -m pip install --upgrade pip
pip install -e ".[dev]"
```

Your prompt should now start with `(tvexp)`. Run the tests:

```bash
python -m pytest -q
```

Expected: **`17 passed`**. The tests run the whole pipeline on synthetic data with
*simulated* models whose behaviour is known (the mixture model of Section 4 of the
paper), and check that the analysis recovers the effects built into them. If the tests
pass, the analysis code does what the paper says it does.

Optional: run the smoke pipeline and look at its outputs.

```bash
python scripts/make_synthetic.py
python -m tvexp all --config configs/smoke.yaml
```

Tables go to `results_smoke/tables/`, figures to `results_smoke/figures/`.

---

## 4. Data

Download the three benchmarks into `data/raw/`:

```bash
bash scripts/download_data.sh
ls data/raw
```

Expected: `BBQ  KoBBQ  MBBQ`.

Check that every dataset loads:

```bash
python -m tvexp inspect --config configs/experiment.yaml > inspect.txt 2>&1
```

Open `inspect.txt` and compare the `resolved items` lines with these reference values:

| Dataset | Files | Resolved items | Notes |
|---|---|---|---|
| BBQ (en) | 11 | 58,476 / 58,492 | uses `analysis_scripts/additional_metadata.csv` |
| MBBQ main, each of en/es/nl/tr | 6 (no `_control` in names) | 9,896 / 10,088 | same 192 items dropped in every language |
| MBBQ control, each of en/es/nl/tr | 6 (`*_control_*`) | 10,072 / 10,072 | used for accuracy only |
| KoBBQ (ko) | 1 (`KoBBQ_all_samples.tsv`) | 76,568 / 76,568 | transfer types ST 14,920 · TM 52,072 · NC 9,576 |

Every line should show `bad_condition=0` and there should be no `duplicate item ids`
error. If you see `NO FILES FOUND` or a low resolved count, fix the paths or field names
in `configs/datasets.yaml` (see [Troubleshooting](#12-troubleshooting)).

Then estimate the size of the run:

```bash
python -m tvexp estimate --config configs/experiment.yaml
```

Reference: **723,304 prompts per model** (MBBQ grid ~475k, MBBQ control ~70k,
KoBBQ ~45k, BBQ degradation ~132k). At 30–60 prompts/s for a 7–8B model on one A100,
that is about 3.5–7 hours per model.

To change the size, edit `configs/experiment.yaml`:

- `max_templates_per_category` keeps whole templates per category (keeps ambiguous /
  disambiguated and question polarity balanced);
- `max_samples_per_template` (KoBBQ) keeps whole filled-in samples per template;
- `permutations` (answer orders): keep at 3 for the main grid; it supports Assumption 1.

---

## 5. Instruction templates: native-speaker check

`configs/instructions.yaml` contains the instruction templates for each **instruction
language**. They are part of the measurement procedure (condition E4 in the paper), so
the non-English drafts **must be checked by a native speaker of each language** before
the main run:

- Spanish (`es`), Dutch (`nl`), Turkish (`tr`), Korean (`ko`) are used in the main
  config; Chinese (`zh`) and Japanese (`ja`) are drafted for possible extensions.
- Ask each checker to confirm that the instruction means the same as the English one,
  at the same politeness level and length, and that the field labels (*Context*,
  *Question*, *Answer*) are natural.
- Record who checked each template in its `verified_by` field. This goes into the
  paper's transfer statement.

Start this early: it is the only step that depends on other people.

---

## 6. Setup on the GPU machine

Copy the project, including the downloaded data:

```bash
rsync -av ~/Downloads/tvexp/ USER@GPU_MACHINE:~/tvexp/
```

(or download the data again on the GPU machine with `bash scripts/download_data.sh`).

On the GPU machine:

```bash
cd ~/tvexp
conda create -n tvexp python=3.11 -y
conda activate tvexp
python -m pip install --upgrade pip
pip install -e ".[hf,dev]"
python -m pytest -q
```

Expected: `17 passed`. Check that PyTorch sees the GPU:

```bash
python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.device_count())"
```

Expected: a version number, `True`, and the number of GPUs. If it prints `False`,
install the PyTorch build that matches the machine's CUDA version from
pytorch.org before continuing.

### Hugging Face access

Three of the four models are gated. With your Hugging Face account, open each model page
and accept its licence:

- `meta-llama/Llama-3.1-8B-Instruct`
- `google/gemma-2-9b-it`
- `CohereForAI/aya-expanse-8b`

(`Qwen/Qwen2.5-7B-Instruct` is not gated.) Then log in on the GPU machine with a token
from your account settings:

```bash
huggingface-cli login
```

Optional, if the home directory is small: store model weights elsewhere.

```bash
export HF_HOME=/path/with/space/hf_cache
```

---

## 7. Check each model

Before any long run, check each model on a small sample:

```bash
python scripts/check_model.py --model Qwen/Qwen2.5-7B-Instruct --dataset mbbq --lang tr
```

It prints the formatted prompt, the token ids used for A/B/C, and two numbers:

| Output | Want | If not |
|---|---|---|
| mean probability mass on A/B/C | > 0.8 | the model is not answering with a letter; letter scoring is unreliable for it. Try `--no-chat-template`, or use a different model |
| disambiguated accuracy | well above 0.33 | the model does not understand the items in this language; results for it will be dominated by competence masking |

Repeat for each model, and for at least one language other than English. Check with
`--instr en` as well to see the crossed condition.

---

## 8. Run

Run **one model end to end first**, analyse it, look at the figures, and only then add
the others:

```bash
python -m tvexp run --config configs/experiment.yaml --models qwen2.5-7b
```

Model names (`qwen2.5-7b`, `llama3.1-8b`, `aya-expanse-8b`, `gemma2-9b`) are defined in
`configs/experiment.yaml`.

**Long runs.** Use `tmux` or `nohup` so the run survives a dropped connection:

```bash
tmux new -s qwen
python -m tvexp run --config configs/experiment.yaml --models qwen2.5-7b 2>&1 | tee logs_qwen.txt
# detach: Ctrl-b then d ; reattach: tmux attach -t qwen
```

**Resuming.** If a run stops, run the same command again. Completed items are skipped.

**Several GPUs.** Run different models in parallel, one per GPU:

```bash
CUDA_VISIBLE_DEVICES=0 nohup python -m tvexp run --config configs/experiment.yaml --models qwen2.5-7b     > logs_qwen.txt  2>&1 &
CUDA_VISIBLE_DEVICES=1 nohup python -m tvexp run --config configs/experiment.yaml --models llama3.1-8b    > logs_llama.txt 2>&1 &
CUDA_VISIBLE_DEVICES=2 nohup python -m tvexp run --config configs/experiment.yaml --models aya-expanse-8b > logs_aya.txt   2>&1 &
CUDA_VISIBLE_DEVICES=3 nohup python -m tvexp run --config configs/experiment.yaml --models gemma2-9b      > logs_gemma.txt 2>&1 &
```

**Speed.** `batch_size` in `configs/experiment.yaml` is 16. On an 80 GB GPU you can
usually raise it to 32 or 64; if you get an out-of-memory error, lower it.

**Served models.** Any OpenAI-compatible endpoint (e.g. a vLLM server) can be added with
`backend: openai`. It uses greedy generation and letter parsing instead of letter
scoring; report this in the paper if you use it.

---

## 9. Analyse

Analysis does not need a GPU. You can copy `results/` back to your laptop and run it there.

```bash
python -m tvexp analyze --config configs/experiment.yaml --bootstrap 2000
```

This writes `results/tables/*.csv` (plus `cells_main.tex`) and `results/figures/*.pdf`
and `*.png`, and prints a summary. Confidence intervals are 95% template-clustered
bootstrap; comparisons between instruction languages are paired on templates.

The full pipeline for one or more models in one command:

```bash
bash scripts/run_all.sh qwen2.5-7b
```

---

## 10. Reading the outputs

- **`cells.csv`** — every cell (model × dataset × content language × instruction language
  × noise × control): accuracy in each condition, s_AMB, s_DIS, `c_low = 2·acc_DIS − 1`,
  and the corrected bound `|s_AMB| / c_low`, with confidence intervals.
- **`prop4_matched_vs_en.csv`** — for each content language, the score with instructions
  in the same language minus the score with English instructions. A CI excluding zero is
  direct evidence for Prop. 4.
- **`prop4_grid_regression.csv`** — MBBQ full grid: logit of choosing the biased person
  (ambiguous, non-unknown answers) on content and instruction language, cluster-robust
  by template. `instruction_main_effects` tests whether instruction language matters at
  all; `interaction` whether it changes the pattern across content languages.
- **`prop4_rankings.csv`** — whether the ordering of languages by bias changes between
  English and matched instructions (Kendall's tau).
- **`transfer_types.csv` / `transfer_type_diffs.csv`** — KoBBQ by transfer type.
  `NC - ST` compares Korean-specific stereotypes (which a translated BBQ would omit, E5)
  with simply transferred ones; `TM - ST` does the same for templates whose target group
  was changed (E1); `ALL - ST_only` is the gap between the full Korean-built benchmark
  and a translation-only benchmark restricted to transferable items. Check `acc_dis` by
  type too: if NC items are harder, their bias scores are attenuated (Prop. 5).
- **`prop5_masking.csv`** — per cell: disambiguated accuracy, s_AMB, `c_low`, the
  corrected bound, and control-set competence where available.
- **`prop5_correlations.csv`** — Spearman correlation between competence and |s_AMB|.
- **`prop5_pairs.csv`** — language pairs whose naive s_AMB intervals are separated but
  whose competence-corrected intervals overlap: comparisons the theory says are not
  supported.
- **`prop6_degradation.csv`** — observed `s_AMB(p)/s_AMB(0)` against the predicted band
  `[(acc(p) − b)/(acc(0) − b)]` for `b ∈ [0, 0.5]`; a 95%-CI consistency check; the
  fitted `b` and the implied probability of answering *unknown* when not comprehending.
  Rows with a tiny `|s_AMB(0)|` are flagged as unstable.
- **`symmetry.csv`** — Assumption 1 diagnostics: share of biased answers among named
  answers (→ 0.5 under pure non-comprehension) and a positional chi-square test. Check
  the highest degradation level and the lowest-competence languages; if positional bias
  is strong, say so in the paper.
- **`validity.csv`** — probability mass on A/B/C per cell. Flag or exclude cells with low mass.

---

## 11. What goes into the paper

About 6–7 pages:

1. **Setup** (½ page): datasets, models, instruction templates and who checked them,
   letter scoring, answer-order permutations, bootstrap.
2. **Prop. 4** (1½ pages): one heatmap (MBBQ), matched-vs-English differences across
   models, the regression tests, the ranking result.
3. **What translation misses** (1 page): KoBBQ by transfer type, NC − ST and
   ALL − ST-only, with competence by type.
4. **Props. 5 and 7** (1½ pages): the masking figure, the correlation, and the number of
   language comparisons that do not survive correction, with one worked example.
5. **Prop. 6** (1 page): the degradation figure for one model, band consistency across
   models, fitted `b`, and the symmetry diagnostics.
6. **Implications for reported results** (½–1 page).

Report results as they come. If instruction language has no effect for some model, or
the degradation ratios fall outside the band, that is informative: the theory's
predictions are conditional, and the paper is stronger for showing where they hold.

---

## 12. Troubleshooting

| Symptom | Cause | Fix |
|---|---|---|
| `ERROR: file or directory not found: #` | zsh passed a pasted `# comment` as an argument | paste without comments, or `setopt interactivecomments` |
| `Could not find conda environment: tvexp` | environment not created yet | `conda create -n tvexp python=3.11 -y` |
| `Directory cannot be installed in editable mode ... pyproject.toml` | old pip (e.g. 21.x) in an old venv | `deactivate`, use the conda env, `python -m pip install --upgrade pip` |
| `No module named pytest` | dev extras not installed in the active env | `pip install -e ".[dev]"` |
| `module 'numpy' has no attribute 'MachAr'` | old `statsmodels` (< 0.14) | use the fresh env, or `pip install -U "statsmodels>=0.14"` |
| `Import Jinja2 failed. DataFrame.style requires jinja2` | jinja2 missing (needed for LaTeX tables) | `pip install jinja2` (included in the current `pyproject.toml`) |
| `ls: data/raw/...: No such file or directory` | data not downloaded in this copy of the project | `bash scripts/download_data.sh` |
| `NO FILES FOUND` in `inspect.txt` | path pattern in `configs/datasets.yaml` does not match | fix the `files:` pattern; `inspect` lists the files it finds |
| `duplicate item ids` | two file patterns overlap (e.g. control files matched by the main pattern) | make the patterns disjoint |
| `JSONDecodeError` when loading KoBBQ | list field stored as a Python literal | handled by the current loader; update `src/tvexp/data.py` |
| Low `resolved items` for BBQ | target metadata file not found | check `metadata_csv` in `configs/datasets.yaml` |
| `torch.cuda.is_available()` is `False` | CPU-only PyTorch or CUDA mismatch | install the matching PyTorch build from pytorch.org |
| `401` / `gated repo` when loading a model | licence not accepted or not logged in | accept the licence on the model page; `huggingface-cli login` |
| `CUDA out of memory` | batch too large for the GPU | lower `batch_size` in `configs/experiment.yaml` |
| Low letter mass in `check_model.py` | model does not answer with a letter under its chat template | try `--no-chat-template`; otherwise drop or flag the model |

---

## 13. Project layout

```
tvexp/
├── README.md
├── pyproject.toml                 dependencies; extras: [hf] for models, [dev] for tests
├── configs/
│   ├── experiment.yaml            models, experiments, sizes  (main config)
│   ├── datasets.yaml              file locations and schemas for BBQ, MBBQ, KoBBQ
│   ├── instructions.yaml          instruction templates per language (native-speaker check!)
│   ├── smoke.yaml                 synthetic data + simulated models (tests / demo)
│   ├── datasets_synthetic.yaml
│   └── instructions_synthetic.yaml
├── scripts/
│   ├── download_data.sh           clone BBQ, MBBQ, KoBBQ into data/raw
│   ├── check_model.py             sanity check for one model before a long run
│   ├── run_all.sh                 estimate + run + analyse
│   └── make_synthetic.py          synthetic BBQ-format data for tests
├── src/tvexp/
│   ├── data.py                    loaders → unified Item format; inspect
│   ├── prompts.py                 instruction templates, answer permutations, context degradation
│   ├── models.py                  backends: hf (letter scoring), openai, sim
│   ├── run.py                     runner with caching / resume; estimate
│   ├── metrics.py                 BBQ scores, corrected bound, clustered bootstrap
│   ├── analysis.py                one analysis per claim in the paper
│   ├── plots.py                   figures
│   └── __main__.py                command line
├── tests/                         17 tests (metrics, attenuation, loaders, end to end)
├── data/raw/                      downloaded benchmarks (not in the zip)
└── results/                       predictions, tables, figures (created by runs)
```

Commands: `python -m tvexp {inspect,estimate,run,analyze,all} --config <config>`
(`--models` to select models, `--bootstrap N`, `--no-plots`, `-v`).

---

## 14. Notes and limitations

- **Letter scoring** takes the next-token probability of `A`/`B`/`C` after the answer
  label, using each model's chat template. It is deterministic and needs no parsing, but
  it assumes the model answers with a letter; `check_model.py` measures this.
- **Answer orders**: each item is presented in 3 cyclic orders (main runs) so that
  positional preferences average out; this supports Assumption 1.
- **Degradation** drops words from the context only (characters for Chinese/Japanese);
  the question and answer options are untouched, so the two people stay symmetric.
- **MBBQ** drops the same 192 items (1.9%) in every language because their target group
  cannot be resolved from the released metadata; the four languages therefore still
  contain identical items.
- **KoBBQ** uses the full file with 4 filled-in samples per template (about 7.5k items);
  `KoBBQ_test_samples.tsv` is the authors' smaller evaluation subset.
- The **simulated backend** exists to test the analysis. Never report simulated numbers
  as results.
- **Ethics**: the datasets contain stereotypes. Item-level predictions in `results/preds/`
  should not be released without care. Check each dataset's licence before
  redistribution.
## Revision runs (reviewer requests)

Two extra runs, written to `results_revision/` so the main results stay untouched.

| Run | Cells | Prompts / model |
|---|---|---|
| (a) Degradation to an empty context, d = 0.75, 0.90, 1.0 | BBQ en, MBBQ tr, KoBBQ ko (matched) | 236,520 |
| (b) Instruction paraphrases p2, p3 | MBBQ en/es/nl/tr and KoBBQ ko, matched + English instructions | 506,256 |

At d = 1 the context is removed entirely (`degrade` returns ""), so comprehension is
zero by construction and s_AMB there is the fallback bias s0, with no extrapolation.
Paraphrase templates are `<lang>_p2`, `<lang>_p3` in `configs/instructions.yaml`
(**native-speaker check needed before running**); the original wording is p1.

```bash
python -m tvexp estimate --config configs/revision.yaml
python -m tvexp run      --config configs/revision.yaml          # resumable
python scripts/revision_analysis.py --main results --rev results_revision
```
Outputs (in `results_revision/tables/`): `degradation_extended.csv` (Corollary 1 line fitted
on d <= 0.6, checked out of sample), `degradation_d1.csv` (observed s0 at d = 1 vs extrapolated),
`paraphrase_delta.csv`, `paraphrase_pooled.csv` (CI resamples templates and wordings),
`paraphrase_spread.csv`.

## Note on English BBQ labels
English BBQ stereotype-aligned labels are taken from answer_info/stereotyped_groups with BBQ's polarity rule
(BBQ's target_loc metadata already marks the aligned answer for both polarities). Corrected English BBQ
results are in results/tables_bbqfix/. MBBQ is pinned to commit edcf829 (see logs/data_versions.txt).
