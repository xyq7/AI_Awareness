# AI_Awareness

Code for *Sociodemographic Disparities in Awareness of AI-Driven Job Replacement
in the United States*. Data are available in
[AI_Awareness_Data](https://github.com/xyq7/AI_Awareness_Data).

## Installation

Use Python 3.12. Clone both repositories into the same parent directory:

```bash
git clone https://github.com/xyq7/AI_Awareness.git
git clone https://github.com/xyq7/AI_Awareness_Data.git
cd AI_Awareness
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

On Windows, activate the environment with `.venv\Scripts\activate`.
The data version used for reproduction is
`bb3880824297b769c698b60e580c9a786af1e2b1`; check out this commit in the data
repository to use that exact version.

## Reproduce the manuscript

Run from the `AI_Awareness` directory:

```bash
python reproduce.py --data-dir ../AI_Awareness_Data/data --outdir results
```

No API key is needed when using the released scores. All generated figures and
numerical outputs are saved locally in `results/`, which is excluded from Git.

| Output | Generated files | Calculation |
| --- | --- | --- |
| Figure 1 | `figure1.pdf`, `figure1.png`, `figure1_points.csv` | Respondent-level mean and sample SD by SOC major group, using all 4,816 respondents in `Survey_data.csv`, without weights |
| Figures 2–4 | `figure2.pdf` through `figure4.pdf`, corresponding PNGs, `figures2_4_points.csv`, `figures2_4_F_tests.csv` | Group-specific standardized WLS slopes, 95% intervals and joint F-tests, using the 4,784-person analytical sample from `Survey.csv` |
| Table 1 | `table1_coefficients.csv`, `table1_models.csv`, `table1.tex` | Three WLS models, including coefficients, HC1 standard errors, p-values, significance stars, sample sizes and R-squared |
| Table 2 empirical support | `table2_empirical_support.csv` | Model 2 main effects and Model 3 interactions supporting the study-specific columns; literature-based columns are not calculated from this survey |
| Alternative benchmarks | `alternative_benchmark_correlations.csv` | Unweighted Pearson correlations with pairwise-complete sample sizes, separately for the occupational and analytical samples |
| Occupation-score reconstruction | `occupation_score_reconstruction.csv`, `occupation_score_reconstruction_summary.json` | Direct O*NET code matching, followed by subcategory means for unmatched codes |
| Run information | `sample_flow.json`, `manifest.json` | Sample selection, weights, input hashes and package versions |

PDF figures are vector graphics. Figure 1 error bars are sample standard
deviations; Figures 2–4 use 1.96 times the HC1 standard error.

Figures 2–4 display standardized regression slopes. To reproduce the manuscript's
historical axis text without changing the underlying estimates:

```bash
python reproduce.py --data-dir ../AI_Awareness_Data/data --outdir results --manuscript-labels
```

### Analysis settings

- Subjective scores, AI-assessed scores and age are standardized using unweighted
  sample means and sample standard deviations. Categorical variables are indicators.
- Race weights equal the population target divided by the analytical-sample share:
  White 0.575, Hispanic 0.200, Black 0.137 and Asian 0.067.
- The analytical sample retains gender codes 1 and 2 and complete age and model
  variables. Figure 1 uses the larger occupational sample.
- Model 3 includes interactions of the AI-assessed score with race, gender,
  education, immigration status and age.
- Unadjusted models for Figures 2–4 retain a common intercept and group-specific
  slopes. Adjusted models also include sociodemographic main effects.
- Score reconstruction uses the supplied `2019ONetSOC` code. If a direct match is
  unavailable, it averages released occupation scores sharing the first five
  code characters. It does not reconstruct occupational coding from job descriptions.

## Reproduce Supplementary Table S1

Download the AIOE workbook from the original
[Felten, Raj and Seamans data repository](https://github.com/AIOE-Data/AIOE).
The pinned source revision below is the version used for this reproduction:

```bash
mkdir -p data
curl -L 'https://raw.githubusercontent.com/AIOE-Data/AIOE/adca5fc2cd0e9a659ff05278b7fa7a53f4f324c1/AIOE_DataAppendix.xlsx' -o data/AIOE_DataAppendix.xlsx
python reproduce_supp.py --data-dir ../AI_Awareness_Data/data --aioe-file data/AIOE_DataAppendix.xlsx --outdir results
```

This generates `table_s1.csv` (full precision), `table_s1.tex` (four decimal
places, with sample sizes), and `table_s1_inputs.json` (input hashes and settings).
Generated files stay local.

| Table S1 assessment | Data source | Pairwise N |
| --- | --- | --- |
| AIOE | External workbook, sheet `Appendix A`, column `AIOE`; direct match from survey `2018SOC` to external `SOC Code` | 3,566 |
| LM-AIOE | `Survey.csv`: `Self-LMAIOE` | 3,566 |
| Model-alpha | `Survey.csv`: `gpt4_alpha` | 4,816 |
| Model-beta | `Survey.csv`: `gpt4_beta` | 4,816 |
| Model-gamma | `Survey.csv`: `gpt4_gamma` | 4,816 |
| Ours | `Survey.csv`: `Self-Objective` | 4,816 |

All rows correlate the benchmark with `Self-Subjective` using unweighted Pearson
correlation and pairwise deletion. The approximate SE is
`sqrt((1 - r**2) / (n - 2))`, matching the supplementary table's calculation;
it is not a Fisher-z standard error. The supplementary analysis uses the full
occupational sample rather than the 4,784-person main-text regression sample.
No age/gender exclusions, race weights, missing-score imputation or additional
SOC crosswalk are applied. The AIOE join describes the rule that reproduces the
published table, rather than a separate validation of SOC taxonomy harmonization.
Pairwise sample sizes differ, so the six correlations are not comparisons on an
identical respondent sample.

Please cite Felten, Raj and Seamans (2021), *Occupational, industry, and geographic
exposure to artificial intelligence: A novel dataset and its potential uses*,
Strategic Management Journal 42(12):2195–2217, when using the external AIOE data.

## Run individual existing scripts

These scripts expect a `data/` directory relative to the current working directory:

```bash
mkdir -p data figure/race
cp ../AI_Awareness_Data/data/* data/
python code/regression.py
python code/figures.py
python code/statistics.py
python code/analysis.py
```

- `code/regression.py`: WLS model summaries and group-specific slope plots.
- `code/figures.py`: group-specific slope plots with F-test legends.
- `code/statistics.py`: descriptive statistics and unweighted correlations from
  `Survey_data.csv`; also writes `education_stats.csv`.
- `code/analysis.py`: earlier descriptive and correlation plots under `figure/`.
  These use the earlier unweighted analysis and are not the revised manuscript's
  WLS figures. Use `reproduce.py` for the complete current manuscript outputs.

## Task-level score generation

The released occupational scores are sufficient for manuscript reproduction.
The historical generation scripts are in `data_code/` and require additional
packages, O*NET inputs and an OpenAI API key:

```bash
pip install openai jsonlines
export OPENAI_API_KEY='your-key'
mkdir -p data
cd data
curl -L 'https://www.onetcenter.org/dl_files/database/db_29_0_excel/Occupation%20Data.xlsx' -o 'Occupation Data.xlsx'
curl -L 'https://www.onetcenter.org/dl_files/database/db_29_0_excel/Task%20Statements.xlsx' -o 'Task Statements.xlsx'
cd ..
python data_code/get_task_score.py
python data_code/get_obj_score.py
```

`get_task_score.py` requests task-level scores for 1, 5, 10 and 20 years and
writes `data/task_score.json`. `get_obj_score.py` averages these by occupation
and writes `data/Objective_score.xlsx`. `get_familiarity.py` contains the
historical occupation-familiarity prompt and generation workflow.
These historical API scripts are separate from the tested released-data
reproduction path. They have known retry/export limitations, use a model alias,
and do not guarantee identical historical scores on a new API run.

## License

See [LICENSE](./LICENSE).
