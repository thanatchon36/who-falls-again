# Randomisation protocol

* Unit: individual respondent. Arms: 2x2 factorial (Control, V, T, V+T), equal allocation.
* Strata: age group (18-24, 25-34, 35-44, 45-54, 55-64, 65+) x urban/rural = 12 strata.
* Within each stratum, assignment uses permuted blocks of size 4 (complete randomisation within stratum), implemented in `src/scamwarn/experiment.py::randomise` with a fixed, pre-registered seed. The survey platform receives only the arm label.
* Within-person: each transfer-request message in the test and follow-up blocks independently shows the decision-time prompt with probability 0.5.
* Allocation is concealed from respondents; enumerators in the telephone mode read the screen text verbatim and do not see the arm name.
* Balance is checked on all pre-specified covariates (standardised differences); imbalance is not a reason to re-randomise.
