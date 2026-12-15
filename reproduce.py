"""Reproduce all four main-text figures, Table 1 and numerical outputs.

No API calls. Reads the separately released survey data; never modifies inputs.
See README.md for the distinction between reproduced slopes and correlations.
"""
from pathlib import Path
import argparse
import hashlib
import importlib.metadata
import json
import platform

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

X, Y = 'Self_Objective', 'Self_Subjective'
R = "C(Race, Treatment(reference='White'))"
G = "C(Gender, Treatment(reference='Male'))"
E = "C(Education, Treatment(reference='High school or less'))"
I = "C(Immigration, Treatment(reference='Non-immigrant'))"
CONTROLS = f'{R}+{G}+{E}+{I}+Age_z'
RACES = {2:'Asian',3:'Black or African American',5:'White',6:'Hispanic or Latino'}
EDUCATIONS = ['High school or less','Some college or associate degree',"Bachelor's degree","Master's degree or higher"]
TARGETS = {'White':.575,'Hispanic or Latino':.200,'Black or African American':.137,'Asian':.067}
SOC_NAMES = dict(zip([11,13,15,17,19,21,23,25,27,29,31,33,35,37,39,41,43,45,47,49,51,53],[
 'Management','Business and\nFinancial Operations','Computer and\nMathematical','Architecture and\nEngineering',
 'Life, Physical,\nand Social Science','Community and\nSocial Service','Legal','Education, Training,\nand Library',
 'Arts, Design, Entertainment,\nSports, and Media','Healthcare Practitioners\nand Technical','Healthcare Support',
 'Protective Service','Food Preparation\nand Serving Related','Building and Grounds\nCleaning and Maintenance',
 'Personal Care and Service','Sales and Related','Office and\nAdministrative Support','Farming, Fishing,\nand Forestry',
 'Construction\nand Extraction','Installation, Maintenance,\nand Repair','Production','Transportation\nand Material Moving']))

def stars(p):
    return '***' if p < .001 else '**' if p < .01 else '*' if p < .05 else ''

def education(v):
    if pd.isna(v): return np.nan
    if v <= 6: return EDUCATIONS[0]
    if v <= 10: return EDUCATIONS[1]
    if v == 11: return EDUCATIONS[2]
    return EDUCATIONS[3]

def z(s):
    return (s-s.mean())/s.std(ddof=1)

def prepare(raw):
    d=raw.rename(columns={'Self-Objective':X,'Self-Subjective':Y,'Immigration_status':'Immigration'}).copy()
    for col in [X,Y,'Age']: d[col]=pd.to_numeric(d[col],errors='coerce')
    d.loc[d.Age.eq(0),'Age']=np.nan
    audit={'loaded':len(d),'age_missing_or_zero':int(d.Age.isna().sum()),
           'gender_outside_1_2':int((~d.Gender.isin([1,2])).sum()),
           'age_gender_exclusion_overlap':int((d.Age.isna()&~d.Gender.isin([1,2])).sum())}
    d['Race']=d.Race.map(RACES)
    d['Gender']=d.Gender.map({1:'Male',2:'Female'})
    d['Immigration']=d.Immigration.map({1:'Non-immigrant',2:'Immigrant'})
    d['Education']=d.Education.map(education)
    for col in ['Race','Gender','Education','Immigration']:
        d=d.loc[d[col].notna()].copy()
        audit['after_'+col]=len(d)
    d=d.dropna(subset=[X,Y,'Age']).copy()
    audit['analytic_n']=len(d)
    if not len(d): raise ValueError('Empty analytic sample')
    for col in [X,Y]: d[col]=z(d[col])
    d['Age_z']=z(d.Age)
    if d[[X,Y,'Age_z']].isna().any().any(): raise ValueError('Constant or invalid continuous variable')
    proportions=d.Race.value_counts(normalize=True)
    if set(proportions.index)!=set(TARGETS): raise ValueError('Missing race group')
    d['weight']=d.Race.map({g:TARGETS[g]/proportions[g] for g in TARGETS})
    audit['race_targets']=TARGETS
    audit['race_weights']=d.groupby('Race').weight.first().to_dict()
    return d,audit

def fit(d,formula):
    return smf.wls(formula,d,weights=d.weight).fit(cov_type='HC1')

def savefig(fig,out,name):
    fig.savefig(out/(name+'.pdf'))
    fig.savefig(out/(name+'.png'),dpi=160)
    plt.close(fig)

def figure1(raw,out):
    d=raw.copy()
    d['soc']=d['2018SOC'].astype(str).str.extract(r'^(\d{2})',expand=False).astype(int)
    if not set(d.soc).issubset(SOC_NAMES): raise ValueError('Unknown SOC major group')
    fig,axes=plt.subplots(1,2,figsize=(11.5,7.5),constrained_layout=True)
    rows=[]
    for panel,(col,title) in enumerate([('Self-Objective','AI-assessed Score'),('Self-Subjective','Subjective Score')]):
        s=d.groupby('soc')[col].agg(['mean','std','count']).sort_values('mean')
        for soc,row in s.iterrows(): rows.append({'panel':panel+1,'soc':soc,'label':SOC_NAMES[soc].replace('\n',' '),**row.to_dict()})
        ax=axes[panel]; positions=np.arange(len(s))
        ax.errorbar(s['mean'],positions,xerr=s['std'],fmt='none',ecolor='navy',capsize=3,linewidth=.8)
        ax.scatter(s['mean'],positions,color='navy',s=20)
        ax.set_yticks(positions,[SOC_NAMES[i] for i in s.index],fontsize=7.5)
        ax.set_title(title,fontsize=11); ax.set_xlabel('Score (Range 1 - 7)',fontsize=9)
        ax.set_xlim(1,7); ax.set_xticks(range(1,8)); ax.tick_params(axis='x',labelsize=8)
        ax.grid(True,color='#d0d0d0',linewidth=.5); ax.set_axisbelow(True)
        ax.text(-.33,1.02,'ab'[panel],transform=ax.transAxes,fontsize=14,fontweight='bold')
    savefig(fig,out,'figure1')
    pd.DataFrame(rows).to_csv(out/'figure1_points.csv',index=False)
    return rows

def table1(d,out):
    formulas=[f'{Y}~{X}',f'{Y}~{X}+{CONTROLS}',f'{Y}~{X}+{CONTROLS}+{X}:({R}+{G}+{E}+{I}+Age_z)']
    rows=[]; models=[]; summaries=[]
    for n,formula in enumerate(formulas,1):
        m=fit(d,formula); models.append(m)
        summaries.append({'model':n,'n':int(m.nobs),'r2':m.rsquared,'adjusted_r2':m.rsquared_adj,'formula':formula})
        for term in m.params.index:
            rows.append({'model':n,'term':term,'coefficient':m.params[term],'se_HC1':m.bse[term],'p':m.pvalues[term],
                         'stars':stars(m.pvalues[term]),'ci95_lower':m.conf_int().loc[term,0],'ci95_upper':m.conf_int().loc[term,1]})
    pd.DataFrame(rows).to_csv(out/'table1_coefficients.csv',index=False)
    pd.DataFrame(summaries).to_csv(out/'table1_models.csv',index=False)
    # All coefficient cells and model summaries, directly usable in LaTeX.
    terms=list(dict.fromkeys(row['term'] for row in rows))
    def tex(s): return s.replace('_',r'\_').replace('&',r'\&')
    def term_label(term):
        interaction=term.startswith(X+':')
        name=term[len(X)+1:] if interaction else term
        if '[T.' in name: name=name.split('[T.',1)[1][:-1]
        else: name={X:'AI-assessed (standardized)','Age_z':'Age (standardized)','Intercept':'Constant'}.get(name,name)
        return ('AI-assessed '+r'$\times$ '+' '+name) if interaction else name
    lines=[r'\begin{tabular}{lrrr}',r'\hline',r'Term & Model 1 & Model 2 & Model 3 \\',r'\hline']
    for term in terms:
        cells=[]
        for m in models:
            cells.append('' if term not in m.params else f'{m.params[term]:.3f}{stars(m.pvalues[term])} ({m.bse[term]:.3f})')
        lines.append(tex(term_label(term))+' & '+' & '.join(cells)+r' \\')
    for field,label in [('n','N'),('r2',r'$R^2$'),('adjusted_r2',r'Adjusted $R^2$')]:
        lines.append(label+' & '+' & '.join(str(s[field]) if field=='n' else f'{s[field]:.3f}' for s in summaries)+r' \\')
    lines += [r'\hline',r'\end{tabular}']
    (out/'table1.tex').write_text('\n'.join(lines))
    return rows,summaries,models

def weighted_corr(g):
    a=g[X]-np.average(g[X],weights=g.weight); b=g[Y]-np.average(g[Y],weights=g.weight)
    return np.sum(g.weight*a*b)/np.sqrt(np.sum(g.weight*a*a)*np.sum(g.weight*b*b))

def reconstruct_scores(raw,data_dir,out):
    """Reconstruction consistent with the release, not proof of historical code.

    Direct O*NET occupation match, otherwise average all released occupations
    sharing the first five characters (e.g. 11-91) of the supplied O*NET code.
    The upstream assignment of SOC codes to respondents is not reconstructed.
    """
    rows=[]; summary={}
    specs=[('Objective_score.xlsx','O*NET-SOC Code','20 years','Self-Objective'),
           ('AI_familiarity.xlsx','o_id','score','familarity')]
    for filename,key,value,target in specs:
        table=pd.read_excel(data_dir/filename)
        direct=table.set_index(key)[value]
        means=table.groupby(table[key].str[:5])[value].mean()
        code=raw['2019ONetSOC']; exact=code.map(direct)
        predicted=exact.fillna(code.str[:5].map(means))
        match=np.isclose(predicted,raw[target],rtol=1e-9,atol=1e-9)
        summary[target]={'n':len(raw),'direct_n':int(exact.notna().sum()),'prefix_mean_n':int(exact.isna().sum()),
                         'matched_n':int(match.sum()),'max_absolute_difference':float((predicted-raw[target]).abs().max())}
        detail=pd.DataFrame({'occupation':code,'variable':target,'published':raw[target],'reconstructed':predicted,
                             'method':np.where(exact.notna(),'direct','first_five_character_mean'),'match':match})
        rows.extend(detail.drop_duplicates().to_dict('records'))
    pd.DataFrame(rows).to_csv(out/'occupation_score_reconstruction.csv',index=False)
    (out/'occupation_score_reconstruction_summary.json').write_text(json.dumps(summary,indent=2))
    return summary

def alternative_correlations(raw,d,out):
    rows=[]
    columns=['Self-Objective','gpt4_alpha','gpt4_beta','gpt4_gamma','human_alpha','human_beta','human_gamma','automation','gpt4_alt_beta','Self-LMAIOE']
    for name,subset in [('occupational_4816',raw),('analytic_4784',raw.loc[d.index])]:
        for col in columns:
            if col not in subset: continue
            pair=subset[['Self-Subjective',col]].apply(pd.to_numeric,errors='coerce').dropna()
            r=pair.iloc[:,0].corr(pair.iloc[:,1])
            rows.append({'sample':name,'benchmark_column':col,'pairwise_n':len(pair),'pearson_unweighted':r})
    pd.DataFrame(rows).to_csv(out/'alternative_benchmark_correlations.csv',index=False)

def other_figures(d,out,manuscript_labels):
    specs=[(2,'Gender',G,['Male','Female'],'Male','By gender'),
           (3,'Race',R,['Black or African American','Hispanic or Latino','Asian','White'],'White','By race/ethnicity'),
           (4,'Education',E,EDUCATIONS,EDUCATIONS[0],'By education')]
    points=[]; tests=[]; correlations=[]
    for number,col,factor,groups,base,title in specs:
        fig,ax=plt.subplots(figsize=(6,4))
        terms=[f'{X}:{factor}[T.{g}]' for g in groups if g!=base]
        for j,adjustment in enumerate(['Unadjusted','Adjusted']):
            formula=f'{Y}~{X}+{X}:{factor}'+(f'+{CONTROLS}' if j else '')
            m=fit(d,formula)
            restriction=np.zeros((len(terms),len(m.params)))
            for k,t in enumerate(terms): restriction[k,m.params.index.get_loc(t)]=1
            ft=m.f_test(restriction)
            tests.append({'figure':number,'adjustment':adjustment,'F':float(ft.fvalue),'df_num':int(ft.df_num),'df_denom':int(ft.df_denom),'p':float(ft.pvalue)})
            estimates=[]; errors=[]
            for group in groups:
                contrast=np.zeros(len(m.params)); contrast[m.params.index.get_loc(X)]=1
                if group!=base: contrast[m.params.index.get_loc(f'{X}:{factor}[T.{group}]')]=1
                beta=float(contrast@m.params); se=float(np.sqrt(contrast@m.cov_params()@contrast))
                estimates.append(beta); errors.append(se)
                points.append({'figure':number,'adjustment':adjustment,'group':group,'n':int(d[col].eq(group).sum()),
                               'slope':beta,'se_HC1':se,'ci95_lower':beta-1.96*se,'ci95_upper':beta+1.96*se})
            ptext='p < 0.001' if ft.pvalue<.001 else f'p = {ft.pvalue:.3f}'
            label=f'{adjustment}: F({int(ft.df_num)}, {int(ft.df_denom)}) = {float(ft.fvalue):.2f}, {ptext}'
            ax.errorbar(np.arange(len(groups))+(-.12 if j==0 else .12),estimates,yerr=1.96*np.array(errors),fmt='o' if j==0 else '^',capsize=3,label=label)
        labels=[g.replace('Black or African American','Black or African\nAmerican').replace('Hispanic or Latino','Hispanic\nor Latino').replace('Some college or associate degree','Some college or\nassociate degree').replace("Master's degree or higher","Master's degree\nor higher") for g in groups]
        ax.set_xticks(np.arange(len(groups))); ax.set_xticklabels(labels); ax.set_title(title)
        ax.set_ylabel('Correlation' if manuscript_labels else 'Standardized regression slope')
        ax.axhline(0,linewidth=1); ax.legend(frameon=False,fontsize=8); fig.tight_layout()
        savefig(fig,out,f'figure{number}')
        for group,g in d.groupby(col): correlations.append({'figure':number,'group':group,'pearson_unweighted':g[X].corr(g[Y]),'pearson_race_weighted':weighted_corr(g)})
    pd.DataFrame(points).to_csv(out/'figures2_4_points.csv',index=False)
    pd.DataFrame(tests).to_csv(out/'figures2_4_F_tests.csv',index=False)
    pd.DataFrame(correlations).to_csv(out/'correlations_not_plotted_slopes.csv',index=False)
    return points,tests

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir',type=Path,required=True)
    parser.add_argument('--outdir',type=Path,default=Path('results'))
    parser.add_argument('--manuscript-labels',action='store_true',help='Use historical Correlation axis text; estimates remain WLS slopes.')
    args=parser.parse_args(); out=args.outdir; out.mkdir(parents=True,exist_ok=True)
    raw=pd.read_csv(args.data_dir/'Survey.csv'); descriptive=pd.read_csv(args.data_dir/'Survey_data.csv')
    d,flow=prepare(raw)
    rows,summaries,models=table1(d,out)
    fig1=figure1(descriptive,out)
    points,tests=other_figures(d,out,args.manuscript_labels)
    alternative_correlations(raw,d,out)
    reconstruction=reconstruct_scores(raw,args.data_dir,out)
    obj=pd.read_excel(args.data_dir/'Objective_score.xlsx')
    merged=raw.merge(obj,left_on='2019ONetSOC',right_on='O*NET-SOC Code',how='left',validate='many_to_one')
    valid=merged['20 years'].notna()
    pd.DataFrame({'occupation':merged.loc[~valid,'2019ONetSOC']}).value_counts().reset_index(name='n').to_csv(out/'unmatched_occupations.csv',index=False)
    flow.update({'figure1_n':len(descriptive),'figure1_weighted':False,'direct_objective_matches':int(valid.sum()),
                 'direct_scores_equal':int(np.isclose(merged.loc[valid,'Self-Objective'],merged.loc[valid,'20 years']).sum()),
                 'unmatched_respondents':int((~valid).sum()),'occupation_share_of_reported_full_sample_percent':100*len(raw)/8498})
    (out/'sample_flow.json').write_text(json.dumps(flow,indent=2))
    # Table 2 is a qualitative synthesis. Export only this study's numerical support.
    table2=[]
    for group,term in [('Female',f'{G}[T.Female]'),('Older','Age_z'),('Black',f'{R}[T.Black or African American]'),('Asian',f'{R}[T.Asian]'),('Bachelor',f'{E}[T.{EDUCATIONS[2]}]'),('Master or higher',f'{E}[T.{EDUCATIONS[3]}]')]:
        interaction=f'{X}:{term}'
        table2.append({'group_vs_reference':group,'model2_subjective_beta':models[1].params[term],'model2_p':models[1].pvalues[term],
                       'model3_interaction_beta':models[2].params[interaction],'model3_interaction_p':models[2].pvalues[interaction]})
    pd.DataFrame(table2).to_csv(out/'table2_empirical_support.csv',index=False)
    manifest={'python':platform.python_version(),'packages':{p:importlib.metadata.version(p) for p in ['numpy','pandas','scipy','statsmodels','patsy','matplotlib','openpyxl']},
              'inputs_sha256':{f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in args.data_dir.iterdir() if f.suffix in ['.csv','.xlsx']},
              'manuscript_axis_labels':args.manuscript_labels}
    (out/'manifest.json').write_text(json.dumps(manifest,indent=2))
    print(f'Wrote four figures, all plotted estimates/errors, Table 1, F-tests, sample flow to {out}')

if __name__=='__main__': main()
