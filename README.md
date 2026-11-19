# Who Falls, and Who Falls Again?
### Vigilance, Discernment and the Targeting of Scam Warnings

**Author:** Thanatchon Chongmankhong · **Preprint (arXiv format):** [`paper/paper.pdf`](paper/paper.pdf)

Scam warnings are usually judged by whether people fall for fewer scams. This project shows, in a
signal-detection model, that a warning can do this by raising *suspicion of everything* (vigilance)
or by improving the ability to *tell scams from genuine messages* (discernment), and that only the
second is unambiguously welfare-improving. It combines:

| Part | Status of the evidence |
|---|---|
| Theory: 5 propositions (vigilance, discernment, targeting, flag vs boost, speed) | proved + checked numerically |
| Australian Scamwatch (1.36m reports, 2020-2025) and US FTC data (2020-2024) | **real data** |
| Microsimulation of Thai adults: Australian age gradients + Thai police losses, NSO internet use, Thai incidence range; validated against Thai data | **simulated** (partly calibrated to Thai data) |
| Pre-registered 2x2 experiment for Thailand, Thai stimulus bank, dry run | **design + simulated dry run** |

No individual-level data were collected from Thai respondents; Thai aggregates (police, AOC 1441, NSO, a GASA survey, PIER DP 245) are in `data/raw/thai_sources/sources.csv`, one row per number with URL and access date. Every number in the paper comes from
`paper/numbers.tex`, generated from `results/`, and is tagged real / simulated / hypothetical / assumption
in `results/numbers_ledger.csv`.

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

## Reproduce
```bash
pip install -r requirements.txt
make all      # data -> theory -> empirics -> microsim -> sensitivity -> design -> figures -> numbers -> paper
make test     # 13 unit tests
```
Requires a TeX distribution with `pdflatex`, `latexmk`, `xelatex` and the TLWG Loma font (Thai stimuli).
Full rebuild: about 45 minutes on one CPU core.

## Layout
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

## Caveats
References, Thai policy details and Australian policy dates were compiled without database or web access
and are marked for verification (paper, Appendix E).

## Licence
Code: MIT. Paper, figures, field kit and PAP: CC BY 4.0.
