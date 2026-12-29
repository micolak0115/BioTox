"""Audit figures independently from the scored OOF records."""
from pathlib import Path
from fractions import Fraction
from math import ceil
import pandas as pd
import numpy as np

here=Path(__file__).resolve().parent
src=here.parent/'figures/Figure_04/source_data'
root=here.parent
d=pd.read_csv(root/'predictions/oof.csv.gz',float_precision='round_trip').dropna(subset=['y'])
assert len(d)==14813 and d.y.sum()==1228 and d.inchikey.nunique()==1510
assert not d.duplicated(['task','inchikey']).any() and d.groupby('inchikey').fold.nunique().max()==1
f=pd.read_csv(src/'screening_fold.csv').set_index(['percent','task','fold'])
s=pd.read_csv(src/'screening_summary.csv').set_index('percent')
a=pd.read_csv(src/'screening_assay.csv').set_index(['percent','task'])
cases=pd.read_csv(src/'screening_cases.csv')
assert len(f)==180 and len(a)==36 and len(cases)==30
for p in [5,10,20]:
    expected=Fraction(0)
    sets={}
    for (t,fold),g in d.groupby(['task','fold']):
        n=len(g)
        active=set(g.index[g.y==1])
        k=ceil(Fraction(n*p,100))
        expected+=Fraction(k*len(active),n)
        c,l=[set(g.nlargest(k,m).index) for m in ['Chem','Late_L2']]
        row=f.loc[(p,t,fold)]
        assert (n,len(active),k)==(row.n,row.active,row.K)
        for m in ['Chem','Late_L2']:
            ranked=g[m].nlargest(k+1)
            assert ranked.iloc[-1]<ranked.iloc[-2]
        assert row.chem_hits==len(c&active) and row.fusion_hits==len(l&active)
        for ev,ids in [('Rescue',(l-c)&active),('New FN',(c-l)&active),('Correction',(c-l)-active),('New FP',(l-c)-active)]:
            assert row[ev]==len(ids)
            sets.update({i:ev for i in ids})
    if p==10:
        z=d[['inchikey','task']].copy()
        z['event']=[sets.get(i,'Unchanged') for i in d.index]
        wide=z.pivot(index='inchikey',columns='task',values='event').fillna('Missing')
        for panel,ev in [('D','Rescue'),('E','Correction')]:
            sub=cases[cases.panel==panel].set_index('inchikey')
            assert sub.index.equals(wide.eq(ev).sum(axis=1).nlargest(15).index)
            assert (sub[wide.columns]==wide.loc[sub.index]).all().all()
    r=s.loc[p]
    group=f.loc[p]
    totals=group.groupby('task').sum()
    for col in ['K','active','chem_hits','fusion_hits','Rescue','Correction','New FN','New FP','delta_hits']:
        assert r[col]==group[col].sum()
        np.testing.assert_array_equal(a.loc[p].sort_index()[col],totals[col])
    for m,den in [('precision','K'),('recall','active')]:
        for model in ['chem','fusion']:
            np.testing.assert_allclose(r['micro_'+model+'_'+m],r[model+'_hits']/r[den])
            np.testing.assert_allclose(r['macro_'+model+'_'+m],(totals[model+'_hits']/totals[den]).mean())
        np.testing.assert_allclose(a.loc[p].sort_index()['delta_'+m+'_pp'],100*totals.delta_hits/totals[den])
    np.testing.assert_allclose(float(expected),(group.K*group.active/group.n).sum())
    print(p,int(r.K),float(expected),r.chem_hits/float(expected),r.fusion_hits/float(expected),(r.fusion_hits/r.chem_hits-1)*100)
