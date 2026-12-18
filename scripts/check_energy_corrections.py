"""Offline check (cached energies, no GPU): how far would the MP2020 corrections move each re-screened idea?
Report only, changes no verdict. Run from the repo root: python scripts/check_energy_corrections.py
Compares parent structures, before soft-mode following. H and anion corrections are included, so hydride shifts
are not a recommendation."""
import sys,json,warnings;warnings.filterwarnings('ignore')
sys.path.insert(0,'.')
from pathlib import Path
from pymatgen.core import Composition
from pymatgen.entries.computed_entries import ComputedEntry
from pymatgen.entries.compatibility import MaterialsProject2020Compatibility as C
from pymatgen.analysis.phase_diagram import PhaseDiagram,PDEntry
from tc300_worker import pipeline as P, hull_completion as HC
U={'Co':3.32,'Cr':3.7,'Fe':5.3,'Mn':3.9,'Mo':4.38,'Ni':6.2,'V':3.25,'W':6.2}
cp=C(check_potcar=False)
PEROX={'SrO2','BaO2','CaO2','Li2O2','Na2O2','K2O2'}
def corr(comp,e):
    els={x.symbol for x in comp.elements}; hub={k:(U[k] if els&{'O','F'} and k in U else 0) for k in els}
    u=any(hub.values())
    c=ComputedEntry(comp,e,parameters={'run_type':'GGA+U' if u else 'GGA','hubbards':hub if u else {},'is_hubbard':u},
       data={'oxide_type':'peroxide' if comp.reduced_formula in PEROX else 'oxide'})
    r=cp.process_entries([c],verbose=False)
    if not r: raise Exception('no corr '+comp.formula)
    return PDEntry(comp,r[0].energy)
def dist(comp,e,refs):
    d,x=PhaseDiagram(refs).get_decomp_and_e_above_hull(PDEntry(comp,e),allow_negative=True)
    return x*1000,'+'.join(k.composition.reduced_formula for k in d)
jobs=[]
for f in ['rescreen_ideas','review_rerun']:
    for r in json.load(open(f'benchmark/{f}.json',encoding='utf8')).values():
        n=r['name'].split(':')[-1].split(' (')[0]; s=r['stage1']
        jobs.append((r['name'],n,s['parent']['ePerAtom'],s['parent']['eHullMeV'],s['status']))
cache=Path.home()/'.cache'/'tc300-worker'
for name,n,e,old,st in jobs:
    comp=Composition(n); els=sorted(x.symbol for x in comp.elements)
    try:
        refs,_,_=P.reference_entries(els,None,P.MODELS[P.model_key(P.PRIMARY_MODEL)]['cache'],cache,print)
        known={x.composition.reduced_formula for x in refs}
        raw0,_=dist(comp,e*comp.num_atoms,refs)
        if HC.needs_completion(els,[x.composition.reduced_formula for x in refs],raw0)[0]:
            g,_=HC.generated_entries(els,known,None,P.MODELS[P.model_key(P.PRIMARY_MODEL)]['cache'],cache,print)
            refs=refs+HC.drop_candidate_duplicates(g,comp,e)
        raw,d1=dist(comp,e*comp.num_atoms,refs)
        new,d2=dist(comp,corr(comp,e*comp.num_atoms).energy,[corr(x.composition,x.energy) for x in refs])
        print(f"{name:28s} stored {old:7.1f} raw {raw:7.1f} corrected {new:7.1f}  {st:12s} {d1}  =>  {d2}")
    except Exception as x: print(name,'FAILED',repr(x)[:200])
