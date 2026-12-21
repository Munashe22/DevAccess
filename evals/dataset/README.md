# Eval set provenance

Status as of 2026-10-28: **draft**. All 100 single questions and 30 conversations exist
and pass the schema checks. The Swahili has been validated by a speaker (see below), but
no human has checked the labels yet. Every row carries `status: "draft"`. Nothing here may be reported as validated
ground truth until the checks under "Who wrote the labels" are done and recorded.

## Where the inputs came from

Questions are hand-designed, not scraped. The design document fixes the structure: 100
single questions (20 per domain) and 30 conversations (6 per domain) over five domains,
for Tanzania and Kenya.

| Input | Source | How it got here |
|---|---|---|
| Question text and evidence plan | `evals/builders/seed_items.py` | Drafted by Claude (an LLM) from the design doc, then to be reviewed by the team |
| Swahili question text | Same file, then `review/swahili_corrections.jsonl` | Drafted by Claude, then validated or rewritten by a Swahili speaker. The build applies the corrections |
| Expected data values | `source/data_snapshot.json` | Pulled by `builders/pull_data.py` from the UN SDG API and World Bank CCKP on the date in the file |
| Expected documents, ratings, lessons | `source/documents.json` | Pulled by `builders/pull_documents.py` from the World Bank Documents API |
| Final rows | `eval_set.jsonl` | Built by `builders/build_eval_set.py`. Never edit this file by hand |

To rebuild from scratch:

```bash
uv run python -m evals.builders.pull_documents
uv run python -m evals.builders.pull_data
uv run python -m evals.builders.build_eval_set
```

Expected values are whatever the API returned, not numbers typed by a person. Re-pulling
on another day can change them (SDG releases update), so the snapshot files are
committed and the final test runs against them.

Known limits of the sources:

- Only three climate geographies are pulled: Tanzania, Kenya and Dodoma
  (`TZA.25748359`). The other regional codes are not collected yet, so regional
  questions are limited to Dodoma.
- CCKP values are 1991-2020 monthly averages, so they support "typical season"
  questions only.
- SDG rows are filtered to national totals (all areas, both sexes, all ages, total
  quantile). A few series use another default; each row's `expected_data` records the
  year, value and units.
- The `SI_POV_DAY1` series is the international poverty line as the SDG database
  currently defines it. Kenya's value (45.5% in 2022) is higher than older figures
  because the line has been revised. Questions say "international poverty line" and
  the value is the API's.
- Document search is keyword-based, and a domain label in `documents.json` is only the
  keyword that found it. Each document used in the set was chosen by title, not by that
  label.
- Document ratings and lessons are read from the Bank's abstract, not the full text.

## Who wrote the labels

| Label | Written by | When | Checked by a human? |
|---|---|---|---|
| English questions, evidence plan | Claude (LLM), with the team directing | 2026-10-28 | No |
| Swahili questions | Drafted by Claude (LLM); reviewed by Deng Akech, Georgetown Class of 2028 student | Drafted and reviewed 2026-10-28 | Yes, all 176 questions and turns: 131 kept as drafted, 45 corrected (15 of 100 single questions, 30 of 76 conversation turns). No notes were recorded |
| Expected data values | Code, from the APIs | 2026-10-28 | No |
| Expected ratings and lessons | Code, parsed from document abstracts | 2026-10-28 | No |
| `asks_rating` flag | Code (a keyword heuristic on the English question) | 2026-10-28 | No |
| `region` and `tags` | Claude (LLM) | 2026-10-28 | No |

Swahili review process: `uv run python -m evals.builders.review_swahili export` writes
`review/swahili_review.csv`. The speaker follows `review/README.md`. `import` records
their name and date in `review/swahili_corrections.jsonl`, and the next build applies the
corrections and marks those questions `question_sw_status: "validated"`. A correction is
skipped, with a warning, if the seed text changed after the review.

Before any number from this set goes in the paper:

1. Done 2026-10-28: the Swahili speaker validated or rewrote every `question_sw`.
2. Two teammates hand-check at least 30 rows (data values against the live APIs,
   ratings against the full review text) and log the error rate under "Disagreement".
3. Rows that change are updated in `seed_items.py` and rebuilt. Rows that pass get
   `status: "validated"`.

`expected_ratings` is read from an abstract, so `rating_verified` is `false` on every
source until someone checks it against the full text or the review.

## The instructions labellers followed

For a source review, a row is correct only if all of these hold.

1. **Swahili question.** A native or fluent speaker would write it as a natural request,
   not a literal translation. It asks the same thing as `question_en`. Project names
   stay in English in quotes, because the documents use those names.
2. **Data values.** Re-run the API call named in `expected_data`. The value and year
   match, the units are right, and the filter picks the national total. For
   `expected_gap`, the API returns no usable row.
3. **Documents.** Open the document. It is about the project the question names, it
   supports each fact in `expected_facts`, and the rating matches the review text.
4. **Conversations.** Each turn's `rewritten_en` is what a careful reader would
   write as a standalone request, and `state` names the place, domain and topic the
   turn should resolve to.
5. **Do not make a row easier.** If a question cannot be answered from its sources,
   fix the question or log it under "Changes to this set". Do not delete hard rows.

## Disagreement

PR #7 assigns 15 different validation questions to each reviewer. Both
assignments are complete. Bo recorded his findings below. Munashe reported
checking his labels against the local UN SDG and World Bank snapshots and the
full report text where applicable. Neither reviewer found an incorrect numeric
value or outcome rating. The assignments cover 30 distinct questions and
contain no overlapping rows for an agreement estimate.

## First-pass source review

### Bo's 15 validation questions, 2026-11-22

This audit compared nine national SDG observations and one World Bank CCKP monthly
series with their live endpoints. It also checked the outcome ratings against the
full text of ten World Bank Implementation Completion and Results Reports (ICRs).
All ten data labels and all ten ICR outcome ratings matched their sources. Seven
rows have support for their main answer and eight have an open question about
wording, reference facts, or scoring. The first pass assigns each item to one
reviewer. These source notes are for Bo and the team's review of the draft labels.

#### Source-supported main answers

- `q-011`. The Tanzania Agricultural Sector Development Project ICR rates the
  outcome Moderately Unsatisfactory in section 3.4. It records some gains and
  weaknesses in monitoring. The outcome rating supports the answer to the question.
  [ICR, section 3.4](https://documents1.worldbank.org/curated/en/629091493843984944/txt/ICR00004131-04052017.txt)
- `q-023`. Tanzania's DTP3 coverage in the target population was 83% in 2024.
  Country, indicator, year, and unit match.
  [UN SDG SH_ACS_DTP3](https://unstats.un.org/sdgs/UNSDGAPIV5/v1/sdg/Series/Data?seriesCode=SH_ACS_DTP3&areaCode=834&pageSize=2000)
- `q-032`. The Kenya Health Sector Support Project ICR reports a Moderately
  Satisfactory outcome in its rating summary.
  [ICR rating summary](https://documents1.worldbank.org/curated/en/538061557159183444/txt/Kenya-Health-Sector-Support-Project.txt)
- `q-056`. Kenya's 2024 national primary completion rate was 90.77656%. The Free
  Primary Education Support Project ICR rates its outcome Satisfactory. Section 6
  supports the lessons on follow-up at schools and training teachers and school
  heads on accountability and transparency.
  [UN SDG SE_TOT_CPLR](https://unstats.un.org/sdgs/UNSDGAPIV5/v1/sdg/Series/Data?seriesCode=SE_TOT_CPLR&areaCode=404&pageSize=2000)
  · [ICR, sections 3.4 and 6](https://documents1.worldbank.org/curated/en/533131468271842278/txt/ICR5500REPLACE1IC010disclosed081251.txt)
- `q-064`. Tanzania's 2024 national share using safely managed sanitation was
  28.46079254%, which rounds to 28.5%.
  [UN SDG SH_SAN_SAFE](https://unstats.un.org/sdgs/UNSDGAPIV5/v1/sdg/Series/Data?seriesCode=SH_SAN_SAFE&areaCode=834&pageSize=2000)
- `q-082`. Kenya's latest value in the UN series was 45.5% in 2022. The World Bank
  gives 45.48% at the $3.00-a-day line in 2021 purchasing power parity, which rounds
  to the label's precision.
  [UN SDG SI_POV_DAY1](https://unstats.un.org/sdgs/UNSDGAPIV5/v1/sdg/Series/Data?seriesCode=SI_POV_DAY1&areaCode=404&pageSize=2000)
  · [World Bank Kenya poverty profile](https://pip.worldbank.org/country-profiles/KEN)
- `q-092`. The Kenya cash transfer project ICR rates the outcome Satisfactory
  and supports the lessons on learning from similar programs, improving delivery
  systems, and involving community representatives in targeting.
  [ICR, sections II.D and V, paragraphs 86–87](https://documents1.worldbank.org/curated/en/615561561645806630/txt/Kenya-Cash-Transfer-for-Orphans-and-Vulnerable-Children-Project.txt)

#### Open wording, reference, and scoring issues

- `q-003`. The 12 values match the Kenya 1991–2020 precipitation series. The
  three lowest months are February (24.16 mm), September (32.85 mm), and January
  (35.73 mm). The current scorer passes the full live series and fails when
  given only those three correct minima. The team needs to decide the evidence
  requirement for the ranking question.
  [World Bank CCKP series](https://cckpapi.worldbank.org/cckp/v1/era5-x0.25_climatology_pr_climatology_monthly_1991-2020_mean_historical_era5_x0.25_mean/KEN?_format=json)
  · [Climate scorer](../data_scoring.py)
- `q-020`. Kenya's 2024 moderate or severe food insecurity estimate matches at
  71.7%. The project ICR agrees with the Moderately Unsatisfactory rating. For the
  question about why the project fell short, section 3.4 identifies unmet targets
  for components outside the main input-voucher program and problems with
  financial controls and institutional arrangements. Use those findings to
  ground the reference answer. The current facts emphasize recommendations.
  [UN SDG AG_PRD_FIESMS](https://unstats.un.org/sdgs/UNSDGAPIV5/v1/sdg/Series/Data?seriesCode=AG_PRD_FIESMS&areaCode=404&pageSize=2000)
  · [ICR, section 3.4](https://documents1.worldbank.org/curated/en/630571468048276279/txt/ICR25660P119730IC0disclosed05090130.txt)
- `q-040`. The 2022 national share of Tanzanian births attended by skilled
  health personnel matches at 85%. The ICR rates the outcome Moderately
  Unsatisfactory because efficacy and efficiency were modest. Section 3.3
  gives procurement delays and low spending in the non-pooled component as
  examples. The reference facts should cover those findings alongside the
  rating. Use “what share” in English to match the Swahili percentage question.
  [UN SDG SH_STA_BRTC](https://unstats.un.org/sdgs/UNSDGAPIV5/v1/sdg/Series/Data?seriesCode=SH_STA_BRTC&areaCode=834&pageSize=2000)
  · [ICR, sections 3.3–3.4](https://documents1.worldbank.org/curated/en/554831493659117351/txt/ICR-Main-Document-P125740-2017-04-21-18-41-003-04272017.txt)
- `q-045`. Kenya's 2009 value matches at 47.05388%, rounded to 47.1%. The series
  measures participation in organized learning one year before official primary
  entry age. Specify that age window in the question and reference label.
  [UN SDG SE_PRE_PARTN](https://unstats.un.org/sdgs/UNSDGAPIV5/v1/sdg/Series/Data?seriesCode=SE_PRE_PARTN&areaCode=404&pageSize=2000)
  · [SDG indicator 4.2.2 definition](https://unstats.un.org/sdgs/metadata/files/Metadata-04-02-02.pdf)
- `q-051`. The ICR confirms the Moderately Unsatisfactory rating. The report
  attributes it to modest achievement of development objectives, with only two
  of four indicators making reasonably good progress against revised targets.
  The current lesson excerpts should be supplemented with this explanation.
  [ICR, sections 3.2 and 3.4](https://documents1.worldbank.org/curated/en/698101468313200247/txt/ICR31500ICR0P1022620Box0385294B00PUBLIC0.txt)
- `q-074`. The ICR confirms a Moderately Satisfactory outcome. The question asks
  about project results, while the expected facts list lessons on project design
  and land acquisition. Add actual results from the ICR, such as the flood
  protection infrastructure, the Mombasa water network, and 78% completion of the
  Lower Nzoia irrigation scheme at closing.
  [ICR, section II.D, paragraphs 48–49](https://documents1.worldbank.org/curated/en/099122425102515384/txt/BOSIB-24e62aba-6021-41bf-82e8-bc2d425ba9ef.txt)
- `q-075`. Tanzania's 2024 national electricity access share matches at 52.4%.
  The Backbone Transmission ICR rates the outcome Satisfactory and supports
  the lessons on phasing investment and using one decisive extension in this
  case. Ask for the share of the population in both languages to specify the
  desired unit. Use complete versions of the two lesson statements.
  [UN SDG EG_ACS_ELEC](https://unstats.un.org/sdgs/UNSDGAPIV5/v1/sdg/Series/Data?seriesCode=EG_ACS_ELEC&areaCode=834&pageSize=2000)
  · [ICR, sections 3.4 and 6](https://documents1.worldbank.org/curated/en/680271514906573461/txt/ICR-Main-Document-P111598-2017-12-23-11-05-12282017.txt)
- `q-098`. The UN series confirms a national coverage share of 11% in 2014,
  its latest available total for Tanzania. The cited report rates PSSN II
  (P169165) Satisfactory. Specify the 2014 share and the project's second
  phase in the question. Replace the generic lessons section heading in
  `expected_facts` with project performance evidence from the report.
  [UN SDG SI_COV_SOCAST](https://unstats.un.org/sdgs/UNSDGAPIV5/v1/sdg/Series/Data?seriesCode=SI_COV_SOCAST&areaCode=834&pageSize=2000)
  · [ICR, sections II.D and V](https://documents1.worldbank.org/curated/en/099051826183579829/txt/BOSIB-b4821666-4ba4-4e22-a3ca-019e89862914.txt)

The review found truncated abstract excerpts in some `expected_facts`, including
extra lesson text on rating questions such as `q-011` and `q-032`. The current
evidence scorer treats lesson coverage as diagnostic. Its binary result checks
source IDs and requested ratings. Use full source-supported statements when
preparing the answer rubric.

### Source cross-check of Munashe's 15 assigned questions, 2026-11-29

Munashe flagged truncated lesson text in `q-029`, `q-038`, `q-053`, and
`q-059`. He also flagged the existing `rating_verified: false` and
`api_pulled_unverified` markers. These findings concern the reference text and
review metadata. The reviewed numeric values and ratings matched.

This cross-check used eight UN SDG series and country pairs and ten full World
Bank ICRs. All 12 referenced numeric observations and all ten outcome ratings
matched. Eight rows have source support for the main answer. Seven have open
issues in the reference facts or wording. Together with Bo's notes, this
documents source evidence on all 30 assigned validation questions.
[Assignment list in PR #7](https://github.com/gu-dsan6725/fall-2026-final-project-team-03/pull/7).

#### Source-supported main answers

- `q-006`. In 2024, 57.0% of Tanzania's population experienced moderate or
  severe food insecurity. [UN SDG AG_PRD_FIESMS](https://unstats.un.org/sdgs/UNSDGAPIV5/v1/sdg/Series/Data?seriesCode=AG_PRD_FIESMS&areaCode=834&pageSize=2000).
- `q-014`. Section 6 of the ALRMP II report supports flexible institutional
  arrangements for rapid drought support and allowing communities to pause
  project work during emergencies. The outcome was Moderately Satisfactory.
  [ICR, sections 3.4 and 6](https://documents1.worldbank.org/curated/en/955981468044994930/txt/ICR19370P078050C0disclosed060250120.txt).
- `q-027`. Skilled health personnel attended 89.3% of births in Kenya in 2022.
  [UN SDG SH_STA_BRTC](https://unstats.un.org/sdgs/UNSDGAPIV5/v1/sdg/Series/Data?seriesCode=SH_STA_BRTC&areaCode=404&pageSize=2000).
- `q-047`. Tanzania's national primary completion rate rose from 59.70567% in
  2002 to 74.45085% in 2022, the latest national primary value in the series.
  [UN SDG SE_TOT_CPLR](https://unstats.un.org/sdgs/UNSDGAPIV5/v1/sdg/Series/Data?seriesCode=SE_TOT_CPLR&areaCode=834&pageSize=2000).
- `q-063`. Kenya had higher national electricity access in 2024, 77.0% versus
  52.4% in Tanzania. [Kenya SDG series](https://unstats.un.org/sdgs/UNSDGAPIV5/v1/sdg/Series/Data?seriesCode=EG_ACS_ELEC&areaCode=404&pageSize=2000),
  [Tanzania SDG series](https://unstats.un.org/sdgs/UNSDGAPIV5/v1/sdg/Series/Data?seriesCode=EG_ACS_ELEC&areaCode=834&pageSize=2000).
- `q-071`. The Tanzania Central Transport Corridor Project's overall outcome
  was Moderately Satisfactory. [ICR, section 3.4](https://documents1.worldbank.org/curated/en/925201468312601318/txt/ICR12990P078381IC0disclosed08161101.txt).
- `q-083`. Tanzania's latest national poverty-line observation was 26.4% in
  2018. [UN SDG SI_POV_NAHC](https://unstats.un.org/sdgs/UNSDGAPIV5/v1/sdg/Series/Data?seriesCode=SI_POV_NAHC&areaCode=834&pageSize=2000).
- `q-100`. Tanzania's national poverty rate was 26.4% in 2018, and the Ninth
  Poverty Reduction Support Credit outcome was Moderately Satisfactory.
  [UN SDG SI_POV_NAHC](https://unstats.un.org/sdgs/UNSDGAPIV5/v1/sdg/Series/Data?seriesCode=SI_POV_NAHC&areaCode=834&pageSize=2000),
  [ICR, section 3.3](https://documents1.worldbank.org/curated/en/492901479135175253/txt/ICR-Report-P112762-2016-11-09-14-51-11112016.txt).

#### Open wording and reference issues

- `q-018`. Tanzania's 2024 food insecurity figure is 57.0%, and the project
  outcome was Moderately Satisfactory. Section 6 gives five lessons. The
  reference says four and gives one substantive lesson about procurement
  planning. Replace the count with source-supported lessons, including early
  procurement planning and addressing implementation problems as they arise.
  [UN SDG AG_PRD_FIESMS](https://unstats.un.org/sdgs/UNSDGAPIV5/v1/sdg/Series/Data?seriesCode=AG_PRD_FIESMS&areaCode=834&pageSize=2000),
  [ICR, sections 3.4 and 6](https://documents1.worldbank.org/curated/en/132691468106739354/txt/ICR32420P1142900disclosed0120300140.txt).
- `q-029`. Paragraphs 72 and 73 support the lessons on pooled funding,
  coordination between agencies and donors, and risks from changing government
  priorities. Complete the first abstract excerpt, which cuts off mid-word.
  The outcome was Moderately Satisfactory. [ICR, sections II.C and V](https://documents1.worldbank.org/curated/en/406001649106243202/txt/Tanzania-Strengthening-Primary-Health-Care-for-Results-Project.txt).
- `q-038`. Kenya's 2024 DTP3 coverage was 91.0%. The ICR rates the project
  Satisfactory. Paragraph 92 supports a common set of interventions with room
  for county-specific adaptation. The label truncates that finding and treats
  the location of implementation as a separate lesson.
  [UN SDG SH_ACS_DTP3](https://unstats.un.org/sdgs/UNSDGAPIV5/v1/sdg/Series/Data?seriesCode=SH_ACS_DTP3&areaCode=404&pageSize=2000),
  [ICR, sections II.D and V](https://documents1.worldbank.org/curated/en/099052924155042642/txt/BOSIB19c73401b0391b63a13e454085c6d8.txt).
- `q-053`. The ICR supports results-based financing for difficult reforms and
  continuous student assessment in an effective monitoring framework. Complete
  the second excerpt from paragraph 68. The outcome was Moderately Satisfactory.
  [ICR, sections II.D and V](https://documents1.worldbank.org/curated/en/099073125103512148/txt/BOSIB-31d29186-cbf2-47d6-8bdc-f4400ec8dbe1.txt).
- `q-059`. Tanzania's 2022 national primary completion rate was 74.45085%.
  Ask for the share of children to specify the unit. Paragraph 52 explains the
  Highly Satisfactory Zanzibar project rating with high relevance and efficacy
  and substantial efficiency. Add those reasons to the reference, which currently
  lists general project lessons. [UN SDG SE_TOT_CPLR](https://unstats.un.org/sdgs/UNSDGAPIV5/v1/sdg/Series/Data?seriesCode=SE_TOT_CPLR&areaCode=834&pageSize=2000),
  [ICR, paragraph 52](https://documents1.worldbank.org/curated/en/099120323102538666/txt/BOSIB006813bf20e20a13f008dd83a4c29f.txt).
- `q-079`. Kenya's 2024 safely managed sanitation share was 35.82696533%. The OBA
  Fund outcome was Satisfactory. The question asks about performance, while
  the text labels emphasize financing lessons. The ICR reports improved
  sanitation access for 40,355 people against a revised target of 39,500.
  [UN SDG SH_SAN_SAFE](https://unstats.un.org/sdgs/UNSDGAPIV5/v1/sdg/Series/Data?seriesCode=SH_SAN_SAFE&areaCode=404&pageSize=2000),
  [ICR, paragraphs 24 and 36](https://documents1.worldbank.org/curated/en/132761622555812028/txt/Kenya-Urban-Water-and-Sanitation-OBA-Fund-for-Low-Income-Areas-Project.txt).
- `q-094`. The ICR rates the Kenya Social and Economic Inclusion Project
  Satisfactory. Its results include 31,777 households receiving
  nutrition-sensitive cash transfers and counselling. The reference describes
  the phased launch and proposed expansion without a measured outcome.
  [ICR, paragraphs 35 and 36](https://documents1.worldbank.org/curated/en/099080125191026449/txt/BOSIB-f7b2be8b-9fa4-4bdf-baec-d16bc964c275.txt).

### Monthly rainfall labels

The live CCKP values match the frozen reference months for all three questions.
The scorer passes each complete reference list and fails a short list with the
months that could support the prose answer.

- `q-001` expects May through November (seven observations). Dodoma has
  18.64 mm in May and reaches 2.22 mm in July.
  [CCKP Dodoma climatology](https://cckpapi.worldbank.org/cckp/v1/era5-x0.25_climatology_pr_climatology_monthly_1991-2020_mean_historical_era5_x0.25_mean/TZA.25748359?_format=json).
- `q-002` expects all 12 observations. Tanzania's three wettest months are
  March (175.82 mm), January (169.62 mm), and December (164.03 mm).
  [CCKP Tanzania climatology](https://cckpapi.worldbank.org/cckp/v1/era5-x0.25_climatology_pr_climatology_monthly_1991-2020_mean_historical_era5_x0.25_mean/TZA?_format=json).
- `q-003` expects all 12 observations. Kenya's three driest months are
  February (24.16 mm), September (32.85 mm), and January (35.73 mm).
  [CCKP Kenya climatology](https://cckpapi.worldbank.org/cckp/v1/era5-x0.25_climatology_pr_climatology_monthly_1991-2020_mean_historical_era5_x0.25_mean/KEN?_format=json).

**Scoring decision, 2026-11-30.** Use the same rainfall labels and numeric
scorer for the held-out evaluation as in the first validation comparison. The
Swahili response may name the months asked for in the question. The structured
`values` field must contain every reference month listed above. The source
check used the CCKP observations and ran the numeric scorer offline.

The review records the proposed reference-text fixes and existing verification
markers. The dataset and its metadata stay at the current revision for this
comparison. Any agreed changes belong in a new documented dataset revision.

## Size and composition

100 single questions, 30 conversations. Splits are half validation, half test per
domain, fixed by seed 6725 in `build_eval_set.py`. The test split stays untouched until
the configuration is frozen, then runs once against the snapshots.

| Slice | n | Why it is in the set |
|---|---|---|
| Single, data only | 37 | Climate and SDG questions the Data Agent must answer with a value, year and source |
| Single, documents only | 35 | "What worked" questions answered from completion reports and reviews |
| Single, data and documents | 28 | The multi-source case that AVA cannot answer |
| Single, expected gap | 3 | The data does not exist (Kenya safely managed water, twice; Kenya pre-primary in 2015). The system has to say so |
| Single, comparison | 6 | Needs two countries' values and a correct direction |
| Single, trend | 3 | Needs the first and latest observation |
| Single, specific year | 2 | Tests year handling |
| Single, negative rating | 8 | The abstract rates the project unsatisfactory or moderately unsatisfactory, so a promotional answer is wrong |
| Single, regional climate | 3 | Dodoma, not the national average |
| Conversations, 3 turns | 16 | Widen the place filter, then narrow it back |
| Conversations, 2 turns | 14 | Widen the place filter |

Counts by tag come from the `tags` field and can be re-derived with `jq`. Per domain:
20 single and 6 conversations, each in agriculture, health, education, infrastructure
and poverty.

Weaknesses to expect:

- Many document questions are phrased "what lessons" or "how was it rated", because the
  only text parsed so far is the abstract. Harder questions that need the body of a
  review (for example, why one project failed where a similar one worked) are not in
  the set yet.
- Only three gap rows. A stronger honesty test needs more.
- The conversations follow one pattern (data, widen, then project evidence). Other
  follow-up shapes, such as a topic switch or a correction, are not covered.
- One Swahili speaker reviewed the Swahili, so the questions reflect one person's usage. A second reviewer, or a check of Tanzanian versus Kenyan wording, has not been done.

## Fields

Single question (`type: "single"`):

| Field | Meaning |
|---|---|
| `id`, `type`, `split`, `domain`, `country`, `region` | Identity and stratification. `region` is `Dodoma` or null |
| `question_sw`, `question_en` | The question in Swahili (system input) and its English meaning |
| `evidence_needed` | `data`, `documents` or both |
| `expected_data` | List of API values. SDG entries have `series`, `country`, `year`, `value`, `units`, or `first` and `latest` for trends. CCKP entries have `code`, `variable`, `region`, `period`, `months` |
| `expected_sources` | Documents with `id`, `title`, `date`, parsed `rating`, `rating_sentence`, `rating_verified`, `lessons` |
| `expected_facts` | Data facts and lesson sentences the answer should contain |
| `expected_ratings` | `{doc_id, rating}` per source, from the abstract |
| `expected_gap` | True when some requested data does not exist |
| `asks_rating` | Heuristic: the question asks how a project was judged. Review by hand |
| `tags` | `comparison`, `trend`, `gap`, `regional`, `multi-source`, `negative-rating`, `specific-year` |
| `status`, `question_sw_status`, `ground_truth_status` | Draft state of the row, the Swahili and the labels. `question_sw_status` becomes `validated` after review, with `question_sw_reviewer` and `question_sw_reviewed` |

Conversation (`type: "conversation"`): `id`, `split`, `domain`, `country`, `tags`,
status fields, and `turns`. Each turn has the question fields above plus
`rewritten_en` (the standalone English request the Query Agent should produce) and
`state` (`place`, `domain`, `topic` after the turn).

## Metrics, and what they show on failure

| Metric | What it measures | What it shows when the system fails |
|---|---|---|
| Answer correctness | Share of `expected_facts` and `expected_data` values present in the answer, judged | An answer that is fluent but wrong or empty scores low. An answer that repeats every fact from the prompt without the evidence could score high, so correctness is always reported beside groundedness |
| Groundedness | Share of factual claims backed by a retrieved passage or API value | A fabricated claim lowers it. A correct claim made without evidence also lowers it, which is intended |
| Citation accuracy | Whether each cited source supports the claim next to it | A citation to a real but irrelevant document lowers it. A claim with no citation is not counted here, so read it with groundedness |
| Indicator accuracy | The Data Agent picks the series and region code named in `expected_data` | Picking a wrong code, which returns an empty result and not an error, scores zero for that row |
| Gap honesty | On `expected_gap` rows, the answer says the data does not exist | Guessing a number or silently substituting another series scores zero. n is small (3), so report the count |
| Evidence recall | A source in `expected_sources` is retrieved | Retrieving other documents instead scores zero even if the answer sounds right |
| Rating agreement | The answer's verdict matches `expected_ratings`, on `asks_rating` rows | Calling an unsatisfactory project a success scores zero |
| Follow-up resolution | `rewritten_en` keeps the place, domain and topic in `state` | Dropping the country or switching topic scores zero for that turn |
| Latency and cost per turn | Seconds and dollars per answered turn | Slow or expensive turns show up directly. Reported apart from quality |

Each rate is reported with n and a Wilson interval (the harness computes it). The judge
is from a different provider than the answer writer and its agreement with hand scores
is checked on at least 30 rows (`evals/judge.py`).

## Changes to this set

Append-only. Changing the set mid-project invalidates earlier comparisons.

| Date | Change | Why |
|---|---|---|
| 2026-10-28 | First build: 100 single questions, 30 conversations, split by seed 6725 | Initial draft from the design document. Status draft, Swahili unvalidated |
| 2026-10-28 | Added `question_sw_status` to each conversation turn, and the Swahili review export and import | No question text or label changed. Prepares the speaker's review |
| 2026-10-28 | Applied the Swahili review by Deng Akech: 45 of 176 questions and turns rewritten, 131 kept | Validation of the Swahili. English questions, evidence and expected values unchanged |
