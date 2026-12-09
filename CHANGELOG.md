# Changelog

## 1.1.1 (9 December 2026)
* Paper dated December 2026; PDF rebuilt (content unchanged).
* Web reader at https://thanatchon36.github.io/who-falls-again/paper/ (`make web`), dark README banner
  (`scripts/banner.py`), Hugging Face dataset and Zenodo DOI.

## 1.1.0 (16 November 2026): Thai data
* Added `data/raw/thai_sources/` (sources.csv, policy_facts.csv, PIER DP 245 summary) collected with
  URLs and access dates; raw news pages and PDFs are not redistributed.
* New module `src/scamwarn/thai.py`; microsimulation now uses the Thai police mean loss (66,239 THB per
  complaint, 2025), an exposure gradient scaled by Thai internet use by age (NSO 2024 Q3), and an
  incidence range from Thai data. The Australia-only calibration is kept as robustness (`policies_au.csv`).
* Result change: universal vigilance moved from clearly negative (-255 THB in S3) to near break-even
  (+84 THB in S3; 72% of adults worse off). Training remains far better (+668 THB). Break-even value of a
  genuine message rose from 51 to 116 THB.
* New validation against Thai data (Figure 17): share of victims aged 31-40, repeat victimisation,
  annual loss share. A high-repeat scenario was added.
* Paper: Thai statistics and sourced policy table (Section 2), positioning against PIER DP 245,
  new subsection "Validation against Thai data", updated abstract, limitations and appendix.
* Experimental design results are unchanged: the design uses the Australia-gradient population
  (only the simulated prior-victimisation covariate depends on exposure).

## 1.0.0 (16 November 2026)
* First complete version.
