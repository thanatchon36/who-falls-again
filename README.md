<p align="center"><a href="paper/paper.pdf"><img src="docs/assets/banner.png" alt="Who Falls, and Who Falls Again? Welfare map of simulated Thai adults" width="100%"></a></p>

<p align="center">
<a href="requirements.txt"><img src="https://img.shields.io/badge/python-3-f5a623?style=flat-square&labelColor=0b1020" alt="Python 3"></a>
<a href="https://thanatchon36.github.io/who-falls-again/paper/"><img src="https://img.shields.io/badge/paper-read%20online-f5a623?style=flat-square&labelColor=0b1020" alt="Paper: read online"></a>
<a href="paper/paper.pdf"><img src="https://img.shields.io/badge/paper-PDF-f5a623?style=flat-square&labelColor=0b1020" alt="Paper PDF"></a>
<a href="pap/PAP.md"><img src="https://img.shields.io/badge/pre--analysis%20plan-PAP-f5a623?style=flat-square&labelColor=0b1020" alt="Pre-analysis plan"></a>
<a href="results/numbers_ledger.csv"><img src="https://img.shields.io/badge/data-real%20%2B%20simulated-b0560f?style=flat-square&labelColor=0b1020" alt="Data: real + simulated"></a>
<a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT%20%2F%20CC%20BY%204.0-ffe8a3?style=flat-square&labelColor=0b1020" alt="License MIT / CC BY 4.0"></a>
<a href="https://doi.org/10.5281/zenodo.25012585"><img src="https://zenodo.org/badge/DOI/10.5281/zenodo.25012585.svg" alt="DOI"></a>
<a href="https://huggingface.co/datasets/thanatchon36/who-falls-again"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20dataset-who--falls--again-f5a623?style=flat-square&labelColor=0b1020" alt="Hugging Face dataset"></a>
</p>

<p align="center">
📖 <b><a href="https://thanatchon36.github.io/who-falls-again/paper/">Read the paper online</a></b> ·
📄 <b><a href="paper/paper.pdf">Download the PDF</a></b> ·
📋 <b><a href="pap/PAP.md">Pre-analysis plan</a></b> ·
🧪 <b><a href="fieldkit/">Field kit</a></b> ·
🗂️ <b><a href="data/raw/thai_sources/sources.csv">Thai sources</a></b> ·
🧾 <b><a href="results/numbers_ledger.csv">Numbers ledger</a></b> ·
🤗 <b><a href="https://huggingface.co/datasets/thanatchon36/who-falls-again">Dataset</a></b>
</p>

**Who Falls, and Who Falls Again? Vigilance, Discernment and the Targeting of Scam Warnings.** Scam warnings
are usually judged by whether people fall for fewer scams. This project shows, in a signal-detection model, that
a warning can do this by raising *suspicion of everything* (vigilance) or by improving the ability to *tell scams
from genuine messages* (discernment), and that only the second is unambiguously welfare-improving.

![frequency-severity inversion](paper/figures/fig06_freq_sev.png)

> **Data notice.** No individual-level data were collected from Thai respondents. Thai aggregates (police,
> AOC 1441, NSO, a GASA survey, PIER DP 245) are in `data/raw/thai_sources/sources.csv`, one row per number with
> URL and access date. Every number in the paper comes from `paper/numbers.tex`, generated from `results/`, and is
> tagged real / simulated / hypothetical / assumption in `results/numbers_ledger.csv`.

| Part | Status of the evidence |
|---|---|
| Theory: 5 propositions (vigilance, discernment, targeting, flag vs boost, speed) | proved + checked numerically |
| Australian Scamwatch (1.36m reports, 2020-2025) and US FTC data (2020-2024) | **real data** |
| Microsimulation of Thai adults: Australian age gradients + Thai police losses, NSO internet use, Thai incidence range; validated against Thai data | **simulated** (partly calibrated to Thai data) |
| Pre-registered 2x2 experiment for Thailand, Thai stimulus bank, dry run | **design + simulated dry run** |

## Install and quickstart

```bash
pip install -r requirements.txt
make all      # data -> theory -> empirics -> microsim -> sensitivity -> design -> figures -> numbers -> paper
make test     # 13 unit tests
```

Requires a TeX distribution with `pdflatex`, `latexmk`, `xelatex` and the TLWG Loma font (Thai stimuli).
Full rebuild: about 45 minutes on one CPU core.

| Target | Purpose |
|---|---|
| `data` | Build the Scamwatch panel, FTC tables, WPP population and Thai SMS summaries → `data/processed/` |
| `theory` | Signal-detection propositions, checked numerically |
| `empirics` | Age profiles, frequency-severity inversion, SMS-rule event study |
| `microsim` | Thai-calibrated microsimulation of warning policies |
| `sensitivity` | Global sensitivity analysis of the welfare results |
| `design` | Experiment power, heterogeneous effects and probit Monte Carlo |
| `figures` | All figures and the Thai stimulus sheet → `paper/figures/` |
| `numbers` | `paper/numbers.tex` and the numbers ledger from `results/` |
| `paper` | Build `paper/paper.pdf` with latexmk |
| `web` | Web reader → `docs/paper/index.html`, served at <https://thanatchon36.github.io/who-falls-again/paper/> (needs pandoc) |

## Key results

* **Frequency-severity inversion (real data):** older adults' scam reports involve a loss *less* often
  (Australia 30.8% at 18-24 vs 18.9% at 65+; US 2024 51% vs 21%) but larger losses when they do.
* **Event study of SMS rules fails its pre-trend test** (reported as a negative result).
* **Simulation (Thai-calibrated):** universal vigilance is close to break-even on net (-5 to +175 THB per
  adult per year across scenarios) while leaving 67-76% of adults worse off; it pays only if a missed
  genuine message is worth < ~116 THB. Discernment training: +605 to +731 THB, positive in 99.6% of
  sensitivity draws. (Before Thai data: vigilance -161 to -345 THB.)
* **Validation gap:** the model's repeat-victimisation share (14% of victims over 3 years) is far below
  the 60% reported in a Thai survey.
* **Measurement lesson:** person-level d' falsely detects a discernment effect of a pure criterion
  shift in 77.5% of simulated experiments; a message-level probit is correctly sized (7.5%).

## Research: *Who Falls, and Who Falls Again? Vigilance, Discernment and the Targeting of Scam Warnings*

The working paper by Thanatchon Chongmankhong is in [`paper/`](paper/): a PDF in [`paper/paper.pdf`](paper/paper.pdf)
and its source in [`paper/paper.tex`](paper/paper.tex) and [`paper/appendix.tex`](paper/appendix.tex) (arXiv layout,
[`paper/arxiv.sty`](paper/arxiv.sty)). Every in-text number is generated from `results/`, so `make all` regenerates them all.

- Figures: [`paper/figures/`](paper/figures/) (with `figure_audit.json`) · References: [`paper/refs.bib`](paper/refs.bib)
- Read online: <https://thanatchon36.github.io/who-falls-again/paper/> (built by `make web`)
- Dataset on Hugging Face: [`thanatchon36/who-falls-again`](https://huggingface.co/datasets/thanatchon36/who-falls-again), with the processed data, all results and the stimulus bank
- Pre-analysis plan: [`pap/PAP.md`](pap/PAP.md)
- Field kit: [`fieldkit/`](fieldkit/), with 40 Thai/English stimulus messages, treatments, questionnaire, randomisation and ethics

<p align="center"><img src="paper/figures/fig11_policy.png" alt="Policy comparison: vigilance versus discernment" width="640"></p>

## Repository layout

```
src/scamwarn/   data, sdt (theory), empirics, microsim, sensitivity, experiment, hte, figures, numbers, stimuli
data/raw/       raw inputs (see data/manifest.csv for SHA256 and licences)
results/        all computed results (JSON/CSV)
paper/          paper.tex, appendix.tex, refs.bib, numbers.tex, figures/ (with figure_audit.json)
pap/PAP.md      pre-analysis plan
fieldkit/       stimuli.csv (40 Thai/English messages), treatments, questionnaire, randomisation, ethics
tests/          pytest suite
```

## Data and licences

* ACCC Scamwatch data: copy from a public repository without a licence file; replace with the official
  ACCC file before redistribution.
* FTC Consumer Sentinel Data Books: US government work.
* UN World Population Prospects 2024: CC BY 3.0 IGO.
* Thai SMS corpus: no licence; **not redistributed** in this package (only aggregate statistics).
* `arxiv.sty`: MIT (George Kour).

## Limitations
References, Thai policy details and Australian policy dates were compiled without database or web access
and are marked for verification (paper, Appendix E).

## Citation
See [`CITATION.cff`](CITATION.cff); each release is archived on Zenodo (DOI badge above). License: code MIT; paper, figures, field kit and PAP CC BY 4.0.
