# Pre-analysis plan: Vigilance, discernment and the targeting of scam warnings in Thailand

Author: Thanatchon Chongmankhong. Version 1.0 (November 2026). Status: ready for registration; no data collected.
The analysis code in `src/scamwarn/experiment.py` and `src/scamwarn/hte.py` is part of this plan and has been run end-to-end on simulated data (`results/dry_run.json`).

## 1. Design
* Population: Thai adults (18+) who use a smartphone for messages at least weekly. Online panel, telephone-assisted for 60+; respondents aged 60+ oversampled by a factor of 1.5 with design weights.
* Sample: N = 4,000 completed wave-1 interviews (about 1,000 per arm).
* Arms: 2x2 factorial of a vigilance warning (V) and discernment training (T), stratified by age group x urban/rural (12 strata), permuted blocks of 4.
* Within-person: decision-time prompt (JIT) on each transfer-request message with probability 0.5.
* Task: 8 baseline messages (4 scam, 4 legitimate), treatment screen, 16 test messages (8/8). Follow-up at 4 weeks (16 new messages) and a victimisation survey at 3 months.
* Recommended extension if survey length allows: 32 test messages (16/16) using the same stimulus template; the simulation (Section 8 of the paper) shows this raises heterogeneity detection more than doubling N.

## 2. Hypotheses (experimental)
* H1 (vigilance tax): V lowers the action rate on scam messages and on legitimate messages, raises the criterion c and does not raise discernment d.
* H2 (discernment gain): T raises d and does not raise c.
* H3 (risk is not responsiveness): the rank correlation between baseline susceptibility (baseline action rate on scams) and the individual effect of T on d is below 0.5 (tested via the correlation between baseline susceptibility and the cross-fitted CATE, and via GATES by baseline-susceptibility quintile).
* H4 (decay): the effects of V and T at the 4-week follow-up are at most half their test-block size.
Non-experimental hypotheses (H5 frequency-severity inversion, H6 channel displacement, H7 boost, H8 targeting) are evaluated on complaint data and the microsimulation, as described in the paper.

## 3. Outcomes
Primary family (test block): (a) action rate on scam messages; (b) action rate on legitimate messages; (c) criterion effect dc and (d) discernment effect dd from the message-level SDT probit.
Secondary: person-level Hautus-corrected d' and c (reported, but not used to test H1-H2; see Section 5), confidence calibration, follow-up outcomes, 3-month self-reported victimisation, repeat victimisation and ignored genuine messages.

## 4. Estimators
* Action rates: ANCOVA with the baseline value of the same outcome and stratum fixed effects; HC1 standard errors.
* d and c effects (primary): message-level probit, P(act_ij) = Phi(alpha_j + b_V V_i + b_T T_i + g_V V_i s_j + g_T T_i s_j + controls), s_j = +1 for legitimate and -1 for scam messages, message fixed effects alpha_j, baseline action rates (standardised) and their interactions with s_j as controls; SEs clustered by person. dc_k = -b_k, dd_k = 2 g_k.
* Interaction V x T: reported; the factorial is not powered for small interactions, and main effects are interpreted as averages over the other arm.
* JIT: within-person difference in action rates on transfer-request messages with versus without the prompt, separately for scam and legitimate messages.

## 5. Why the probit is primary
In the simulated dry run and Monte Carlo (40 replications), the person-level Hautus d' falsely registered a discernment effect of V (a pure criterion shift) in 77.5% of replications, while the message-level probit rejected at 7.5% (nominal 5%) and recovered the true dc and dd within 10%.

## 6. Multiple testing
Romano-Wolf step-down adjusted p-values (300 bootstrap draws, resampling individuals) over the 8 primary tests (4 outcomes x {V, T}). Unadjusted p-values are also reported.

## 7. Heterogeneity (training arm)
Pre-specified moderators: age, sex, education, digital literacy, financial literacy, cognitive reflection, trust, loneliness, urban, prior victimisation, baseline d' and c.
* Doubly robust scores with LightGBM outcome models, two-fold cross-fitting, known propensity 0.5.
* Causal forest (econml CausalForestDML, honest, 400 trees) fitted on one fold, predicted on the other.
* Tests: BLP heterogeneity coefficient beta_2 (one-sided, 5%); GATES by quintile; RATE (AUTOC) with bootstrap SE.
* Targeting: depth-2 policy tree on age, digital literacy, education, financial literacy, cognitive reflection, trust and urban; treat when the predicted gain exceeds 0.25 units of measured d'. Compared with "train if 60+" and "train if digital literacy below median".

## 8. Attrition and missing data
Follow-up attrition is tested for differences by arm; Lee (2009) bounds for follow-up outcomes. Item non-response on covariates: missing-indicator method. Exclusions: only respondents failing both attention checks (reported with and without).

## 9. Deviations
Any deviation from this plan will be listed in a dated log, with reasons, in the final paper.
