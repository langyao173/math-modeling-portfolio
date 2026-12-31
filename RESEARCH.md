# About langyao173

I study decisions under uncertainty. In operations research, I ask how much a plan must change when a constraint moves. In statistics and scientific computing, I ask whether waiting for better information improves the decision enough to justify the delay.

**Contact** · [langyao173@outlook.com](mailto:langyao173@outlook.com) · [hy1e25@soton.ac.uk](mailto:hy1e25@soton.ac.uk)

## Education

I spent my first two undergraduate years at Jiangxi University of Finance and Economics (JUFE) and am completing my final two on campus at the University of Southampton. Through the 2+2 undergraduate dual-degree programme, I am working towards a bachelor’s degree from each university.

I entered JUFE through China’s national college entrance examination (Gaokao). I later applied to Southampton through JUFE’s international office. Southampton’s admissions team reviewed my GPA, English language test results and academic reference. I received an offer after the two universities confirmed the arrangements.

To graduate, I must submit two undergraduate dissertations, one to each university, and defend my work orally.

[Southampton’s partnership with JUFE](https://www.southampton.ac.uk/fss-international/partners-and-programmes/jufe.page) · [JUFE’s 2+2 application guide (in Chinese)](https://oec.jxufe.edu.cn/news-show-3546.html)

## How I developed these studies

I carried out the competition modeling, programming and writing for all 14 studies independently. I led the subsequent research.

I publish as `langyao173`. This name appears on the public covers of the data center paper and in the account menu of the [ride-pooling platform screenshot](qpool-quantum-ridepooling/results/stage2/calibration/platform_screenshot.png). Only the account label and its adjacent icon changed in the screenshot. The job details, timing and results are unchanged. The papers retain their team names, identifiers and acknowledgments.

## From competition questions to research questions

The first question in the data center project was how to schedule jobs under a power cap. The follow-up asks how many assignments an operator must be prepared to revise after publishing a schedule. That change in timing makes the starting schedule part of the problem. Two individually good transitions can require incompatible starting points.

The [two-schedule example](ising-challenge2026-datacenter-qubo/transfers.md#9-the-exact-revision-limit-when-the-next-cap-is-unknown) shows the distinction. A similar issue arises in [marketing](meituan2026-coupon-uplift/commitment.md), where the retailer has to decide whether to verify a list of customers before it knows how many copies of each message it can send. [Grid control](orsc-grid-frequency-response/availability.md) reverses the timing question. A physical delay means that waiting for the excursion can make a successful intervention impossible.

## Use of generative AI

I used generative AI during the post-contest research to challenge assumptions, look for counterexamples and explore alternative formulations. It also assisted with implementation, numerical experiments, figures and the preparation of the English editions. I take responsibility for the research choices and the claims I present here.

Contest-stage use varied by event. The [first MathorCup paper, PDF page 30](mathorcup2026-bigdata-a-beer/paper/MCB2600347_paper_zh.pdf#page=30) records help from ChatGPT and Codex with literature searches, model and derivation drafts, Python code, testing and revisions, and feedback from Gemini on figures. The [Math Weekly paper, PDF page 25](math-weekly2026-robot-deployment/paper/robot_deployment_zh.pdf#page=25) records that I used no AI tools during that competition. The original statements apply to their respective submissions.

## Publication history

| Public edition | What it contains |
|---|---|
| [22 November 2026](https://github.com/langyao173/math-modeling-portfolio/commit/69bf373b4f307a81ceccb4601c25a93204d35998) | Eleven projects with their initial extensions. |
| [27 December 2026](https://github.com/langyao173/math-modeling-portfolio/commit/8c4d7931cab880ac582b05606f3e7846ad8ad350) | English editions of 14 studies, including robot procurement, the second MathorCup round and grid frequency response. |
| [Collected edition](reanalysis/collection.pdf) | The earlier English papers, a short note on common prices and a second series of studies on decisions under changing constraints. |
| [Quota sensitivity study](https://github.com/langyao173/math-modeling-portfolio/commit/655640269bcc86794fea859cb509ffd05f28a70f) | The [optimal transport calculation](meituan2026-coupon-uplift/quota_shift.md) extends the email analysis beyond the collected edition. |

These dates mark the original public releases. On 31 December 2026 I standardized the author credit as `langyao173` across the archive. The linked commits preserve the original dates and reflect the updated byline. The competition years in the table below identify the events. I count the two MathorCup rounds separately because they ask different questions and have separate papers. They share a project folder. The English papers combine the competition model with subsequent work. The linked competition records below preserve the earlier material.

## Competition records

| Event and topic | Competition material | Project notes |
|---|---|---|
| APMCM 2024 C · Pet demand · Third Prize | [Paper](apmcm2024-c-pet-industry/paper/Capmcm24201771_paper_en.pdf) | [Population forecasting](apmcm2024-c-pet-industry/README.md) |
| ORSC 2025 · Grid frequency | [Paper](orsc-grid-frequency-response/paper/grid_frequency_zh.pdf) | [Storage control](orsc-grid-frequency-response/README.md) |
| APMCM 2026 B · Chip cooling | [Paper](apmcm2026-b-chip-microchannel/paper/Bapmcm26202913_paper_zh.pdf) | [Microchannel design](apmcm2026-b-chip-microchannel/README.md) |
| APMCM LLM 2026 A · World Cup | [Program notes](apmcm2026-llm-a-worldcup/paper/contest_program_notes_zh.pdf) | [Match forecasts](apmcm2026-llm-a-worldcup/README.md) |
| MathorCup 2026 A · First round | [Paper](mathorcup2026-bigdata-a-beer/paper/MCB2600347_paper_zh.pdf) | [Sensory prediction](mathorcup2026-bigdata-a-beer/README.md) |
| MathorCup 2026 A · Second round | [Paper](mathorcup2026-bigdata-a-beer/second_round/paper/beer_warnings_zh.pdf) | [Assay selection](mathorcup2026-bigdata-a-beer/second_round/README.md) |
| Meituan 2026 · Coupon targeting | [Proposal](meituan2026-coupon-uplift/paper/who_buys_because_of_the_coupon_proposal_zh.pdf) | [Incremental response](meituan2026-coupon-uplift/README.md) |
| FinTechathon 2026 · Credit score stability | [Report](fintechathon2026-credit-score-stability/package/043-%E8%B5%9B%E9%A2%981.pdf) | [Review thresholds](fintechathon2026-credit-score-stability/README.md) |
| ShuWei Cup 2026 C · Warehouse replenishment | [Paper](shuwei2026-c-restocking/paper/CSWBMCM2639496.pdf) | [Pilot selection](shuwei2026-c-restocking/README.md) |
| Inaugural Quantum Computing Application Scenario Challenge 2026 · Ride pooling | [Report](qpool-quantum-ridepooling/paper/QPool_report_zh.pdf) | [Ride admission](qpool-quantum-ridepooling/README.md) |
| Ising Challenge 2026 · Data centers | [Paper](ising-challenge2026-datacenter-qubo/paper/TAILOR_DC_SAFE_paper_zh.pdf) | [Job scheduling](ising-challenge2026-datacenter-qubo/README.md) |
| SpinQ 2026 · Quantum compilation | [Report](lxb-noise-adaptive-quantum-compiler/report/report.pdf) | [Circuit selection](lxb-noise-adaptive-quantum-compiler/README.md) |
| Simulation Challenge 2026 A · Energy transition | [Paper](simulation-challenge2026-a-energy-transition/paper/ACSF2605371_paper_zh.pdf) | [Investment timing](simulation-challenge2026-a-energy-transition/README.md) |
| Math Weekly 2026 · Robot procurement · Undergraduate Second Prize | [Paper](math-weekly2026-robot-deployment/paper/robot_deployment_zh.pdf) | [Service guarantees](math-weekly2026-robot-deployment/README.md) |

[Research overview](README.md) · [Detailed results](CATALOGUE.md) · [Code and data guide](reanalysis/README.md)
