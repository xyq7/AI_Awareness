"""Reproduce Supplementary Table S1 from released survey and external AIOE data.

Uses unweighted Pearson correlations and pairwise-complete observations from
the full occupational sample, not the main text's restricted WLS sample.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd


def reproduce_supplement(data_dir, aioe_file, outdir):
    survey_file = Path(data_dir) / 'Survey.csv'
    data = pd.read_csv(survey_file)
    aioe = pd.read_excel(aioe_file, sheet_name='Appendix A')
    if aioe['SOC Code'].duplicated().any():
        raise ValueError('AIOE occupation codes must be unique for a many-to-one join.')
    # This direct join reproduces the supplementary table's published values.
    # Do not silently substitute 2010SOC, impute missing scores or add a crosswalk.
    data['AIOE'] = data['2018SOC'].map(aioe.set_index('SOC Code')['AIOE'])
    specifications = [
        ('AIOE', 'AIOE'), ('LM-AIOE', 'Self-LMAIOE'),
        ('Model-alpha', 'gpt4_alpha'), ('Model-beta', 'gpt4_beta'),
        ('Model-gamma', 'gpt4_gamma'), ('Ours', 'Self-Objective'),
    ]
    rows = []
    for label, column in specifications:
        pair = data[['Self-Subjective', column]].apply(pd.to_numeric, errors='coerce')
        pair = pair.replace([np.inf, -np.inf], np.nan).dropna()
        n = len(pair)
        if n <= 2 or (pair.nunique() < 2).any():
            raise ValueError(f'{label}: insufficient observations or constant scores.')
        correlation = float(pair.iloc[:, 0].corr(pair.iloc[:, 1]))
        # Historical approximate SE used in the paper; not a Fisher-z SE or CI.
        se = float(np.sqrt((1 - correlation ** 2) / (n - 2)))
        rows.append({'assessment': label, 'column': column, 'n': n,
                     'correlation': correlation, 'se': se})
    result = pd.DataFrame(rows)
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    result.to_csv(outdir / 'table_s1.csv', index=False)
    labels = {'Model-alpha': r'Model-$\alpha$', 'Model-beta': r'Model-$\beta$',
              'Model-gamma': r'Model-$\gamma$'}
    lines = [r'\begin{tabular}{lrrr}', r'\hline',
             r'Objective assessment & N & Correlation & SE \\', r'\hline']
    for row in rows:
        lines.append(f"{labels.get(row['assessment'], row['assessment'])} & {row['n']} & "
                     f"{row['correlation']:.4f} & {row['se']:.4f}" + r' \\')
    lines.extend([r'\hline', r'\end{tabular}'])
    (outdir / 'table_s1.tex').write_text('\n'.join(lines) + '\n')
    manifest = {
        'survey_sha256': hashlib.sha256(survey_file.read_bytes()).hexdigest(),
        'aioe_sha256': hashlib.sha256(Path(aioe_file).read_bytes()).hexdigest(),
        'aioe_source': 'https://github.com/AIOE-Data/AIOE',
        'aioe_sheet': 'Appendix A',
        'join': 'Survey.csv 2018SOC directly matched to Appendix A SOC Code',
        'missing_scores': 'Pairwise deletion; no imputation or crosswalk',
        'weighting': 'None',
        'sample': 'Full occupational sample; no age or gender exclusions',
        'se_formula': 'sqrt((1-r**2)/(n-2))',
    }
    (outdir / 'table_s1_inputs.json').write_text(json.dumps(manifest, indent=2) + '\n')
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', type=Path, required=True)
    parser.add_argument('--aioe-file', type=Path, required=True)
    parser.add_argument('--outdir', type=Path, default=Path('results'))
    args = parser.parse_args()
    result = reproduce_supplement(args.data_dir, args.aioe_file, args.outdir)
    print(result.to_string(index=False, float_format=lambda x: f'{x:.8f}'))
    print(f'Saved Table S1 and input provenance to {args.outdir}')


if __name__ == '__main__':
    main()
