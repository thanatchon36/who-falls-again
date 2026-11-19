# thai_scam_data

Data and document collection for the paper on scam warnings, scam susceptibility and repeat victimisation in Thailand. Only figures from sources that were opened and checked are included. Nothing is estimated. No analysis has been run.

## What is included
- **A1 Thai police (2025):** 380,378 cases, 25,195,936,027 THB; 31-40 age-group share 25.6%. Source: PPTV quoting police (`secondary`).
- **A2 AOC 1441:** calls and accounts suspended, Nov 2023 to Jan 2024 (Thaipost) and Nov 2023 to Aug 2025 (Daily News). Both quote AOC officials (`secondary`). Freeze amounts and the top-5 scam-type breakdowns are included.
- **A3 repeat victimisation:** 60% of victims scammed more than once (GASA Thailand, 2026, `secondary`; small victim base).
- **A4 scam exposure (Thailand 2026):** 79% encountered a scam in past year; 10% lost money or shared information; 58% of encounters engaged; 4% reported to authorities; 72% for 2025 (GASA, `secondary`, sample 1,290).
- **A5 NSO ICT survey 2024 Q3** (primary PDF): internet use and mobile-phone use by five age groups.
- **B1 Bank of Thailand measures** (primary): no links in SMS/email, one device per app, facial verification above 50,000 THB, prior notice of transactions, mule-account controls and 24-hour victim hotline. The source does not state exact effective dates.
- **B2 Emergency Decree 2566 (2023)** (unofficial translation, MDES): commencement clause. **Amendment No. 2 (2568)**: published 12 Apr 2025, in force 13 Apr 2025 (LawPlus, `secondary`).
- **B3 AOC 1441:** 1 Nov 2023 is the first reporting date. Official launch date not verified.
- **B4 FluBot:** start in Australia, August 2021 (ACCC).
- **C1 PIER DP 245** (primary PDF): sample sizes, pop-up disclosure counts and approximate victimisation share.
- **C2 NASC Targeting Scams 2025** (primary report PDF; not a data file): combined losses and report counts for 2024 and 2025; investment losses.

## Main gaps (see `not_found.md`)
- Police totals for 2022-2024 and the age, sex and scam-type breakdowns for police data (A1).
- Mobile banking and online payments by age (A5).
- ACMA C661 and NASC start dates (B4), both unreachable or not in the opened pages.
- ACCC raw data file and its licence (C2).
- Thai author names for PIER DP 245 (C1).

## Caveats
- Several figures are `secondary` (news or law-firm summaries quoting officials). Check against the official release before publication.
- Thai years (พ.ศ.) were converted to AD. The Thai text is in the `notes` field.
- Australian figures are in the currency symbol printed in the report.
- NSO values are read from PDF text extraction. Verify one or two against the rendered page.
- Access date for every row: 2026-11-16.

## Structure
- `sources.csv`: 48 rows
- `policy_facts.csv`: 9 rows
- `raw/`: original downloads, unmodified (file names start with item code)
- `pier245/`: PIER DP 245 PDF and `summary.md`
