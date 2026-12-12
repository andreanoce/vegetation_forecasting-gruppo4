"""P.5.7: ricette e decisioni della campagna, senza accessi a dati o training."""
from __future__ import annotations

import math
from statistics import mean, stdev

from src.core.validation import require
from src.modeling.registry import CAMPAIGN_REFERENCES

STAGES = ('M0', 'M1', 'M2', 'M3', 'M4')
REFS = tuple(CAMPAIGN_REFERENCES)
M5 = 'M5'


def score(record):
    """WIS raw sulla selection interna (meta' selection del 20% di validation)."""
    v = record['wis_val']
    require(math.isfinite(v) and v >= 0, 'WIS non valido.')
    return v


def best(records):
    require(bool(records), 'Nessun candidato.')
    return min(records, key=lambda r: (score(r), r['recipe']['id']))


def passes(candidate, parent, min_gain, max_degradation):
    """Guardrail inclusivi; un riferimento a zero non ammette miglioramento relativo."""
    base = score(parent)
    if base <= 0 or score(candidate) > base * (1-min_gain):
        return False
    return all(candidate[k] <= parent[k] * (1+max_degradation) for k in ('wis_val',))


def ref_recipe(plan, stage, ref, id=None, *, ablation='none', seed=42, hp=None, smoke=False):
    c=plan['common']; stages={s['id']:s for s in plan['stages']}; model=plan['reference_models'][ref]
    capacity={k:model[k] for k in ('hidden','channels','kernel','heads','n_blocks','ff_dim') if k in model}
    capacity.update(hp or {})
    budget=stages[stage]
    return dict(id=id or ref, stage=stage, ref=ref, model=model['name'], seed=seed, ablation=ablation,
                limit=(128 if smoke else budget['fit_limit']) if stage=='M0' else 0,
                epochs=budget['epochs'], fixed_budget=stage in ('M0','M1','M2'),
                patience=stages['M3']['early_stopping_patience'], lr_patience=stages['M3']['scheduler']['patience'],
                lr_factor=stages['M3']['scheduler']['factor'], lr=c['lr'], wd=c['weight_decay'], dropout=c['dropout'],
                num_workers=c['workers'], baselines=stage=='M3' or smoke, **capacity)


def stage_recipes(plan, stage, previous, *, smoke=False):
    require(stage in STAGES, 'Stage non previsto.')
    require(not smoke or stage=='M0', 'Smoke non autorizza M1-M4.')
    require(set(previous)==set(STAGES[:STAGES.index(stage)]), 'Dipendenze stage incomplete.')
    if stage in ('M0','M1'):
        result=[ref_recipe(plan,stage,ref,smoke=smoke) for ref in REFS]
    elif stage=='M2':
        parent=best(previous['M1'])['recipe']['ref']
        result=[ref_recipe(plan,stage,ref,id,ablation=flag) for id,ref,flag in (
            ('A1','C','no_decay'),('A2','T','no_attention'),('A3',parent,'no_calendar'),('A4',parent,'no_future_weather'),
            ('A5','D','contrastive_aux'))]
    elif stage=='M3':
        chosen=promote_m2(plan,previous)
        reduced=next(s for s in plan['stages'] if s['id']=='M3')['reduced_capacity']
        result=[]
        for winner in chosen:
            r=winner['recipe'];ref=r['ref']; ab=r['ablation']
            for i,hp in ((1,{}),(2,{}),(3,reduced[ref])):
                spec=ref_recipe(plan,stage,ref,f'{ref}_H{i}',ablation=ab,hp=hp)
                if i==2:spec['lr']=.0005
                spec['parent_id']=r['id'];result.append(spec)
    else:
        result=[]
        for r in winners_m3(previous):
            for seed in (43,44):
                spec=dict(r['recipe'],stage='M4',id=f"{r['recipe']['id']}_seed{seed}",seed=seed,baselines=False,
                          parent_id=r['recipe']['id'])
                result.append(spec)
    if stage!='M0':
        budget=next(s for s in plan['stages'] if s['id']==stage)
        require(len(result)==budget['max_runs'], 'Numero ricette diverso dal piano.')
    return result


def promote_m2(plan, previous):
    """Una sola ricetta per famiglia: nessuna composizione a posteriori di ablation."""
    cfg=plan['selection']; selected=[]
    for ref in REFS:
        parent=next(r for r in previous['M1'] if r['recipe']['ref']==ref)
        accepted=[r for r in previous['M2'] if r['recipe']['ref']==ref and
                  passes(r,parent,cfg['min_relative_ablation_gain'],cfg['max_relative_ablation_split_wis_degradation'])]
        selected.append(best(accepted) if accepted else parent)
    return sorted(selected,key=lambda r:(score(r),r['recipe']['id']))[:2]


def winners_m3(previous):
    runs=previous['M3'];refs=sorted({r['recipe']['ref'] for r in runs})
    require(len(refs)==2 and len(runs)==6,'Due famiglie con tre ricette M3 ciascuna richieste.')
    return [best([r for r in runs if r['recipe']['ref']==ref]) for ref in refs]


def finalist_statistics(plan, previous):
    """Tre seed per famiglia. Raccomandazione interna, non approvazione del freeze."""
    finalists={};stats=[]
    for winner in winners_m3(previous):
        ref=winner['recipe']['ref'];model=winner['recipe']['model']
        runs=[winner,*[r for r in previous['M4'] if r['recipe']['ref']==ref]]
        require(sorted(r['recipe']['seed'] for r in runs)==[42,43,44], 'Repliche seed incomplete.')
        require(all(r['recipe']['ablation']==winner['recipe']['ablation'] for r in runs), 'Repliche diverse.')
        finalists[model]={str(r['recipe']['seed']):r['run_dir'] for r in runs}
        values=[score(r) for r in runs]
        stats.append(dict(model=model,id=winner['recipe']['id'],seeds=[42,43,44],wis_per_seed=values,
                          wis_mean=mean(values),wis_std=stdev(values),wis_min=min(values),wis_max=max(values),
                          wis_val=mean(r['wis_val'] for r in runs),
                          n_trainable_parameters=winner['n_trainable_parameters'],
                          train_seconds_mean=mean(r['train_seconds'] for r in runs)))
    baseline=min(stats,key=lambda r:(r['wis_mean'],r['id']));cfg=plan['selection']
    tied=[r for r in stats if r['wis_mean']<=baseline['wis_mean']*(1+cfg['relative_tie_band']) and
          all(r[k]<=baseline[k]*(1+cfg['tie_guard_max_relative_split_wis_degradation']) for k in ('wis_val',))]
    recommended=min(tied,key=lambda r:(r['n_trainable_parameters'],r['train_seconds_mean'],r['id']))
    return finalists, sorted(stats,key=lambda r:r['model']), recommended['model']


def training_args(recipe, campaign):
    """Ricetta esatta verificata nei checkpoint, indipendente dal path del run."""
    keys = ('model', 'seed', 'ablation', 'limit', 'epochs', 'fixed_budget', 'patience', 'lr_patience', 'lr_factor',
            'lr', 'wd', 'dropout', 'num_workers', 'baselines', 'hidden', 'channels', 'kernel', 'heads', 'n_blocks',
            'ff_dim')
    return {k:recipe[k] for k in keys if k in recipe}|dict(
        batch=campaign['batch'],val_batch=campaign['val_batch'],device=campaign['device'],
        fixed_manifest=True,val_reduction='equal',calibration_fraction=0.,
        run_scope='exploratory' if campaign['debug'] else 'campaign')


def training_command(python, recipe, campaign, scaler_path, run_dir):
    a=training_args(recipe,campaign)
    result=[python,'-m','src.scripts.train','--mode','train','--scaler-path',str(scaler_path),'--run-dir',str(run_dir)]
    for key,value in a.items():
        flag='--'+key.replace('_','-')
        if isinstance(value,bool):
            if value:result.append(flag)
        elif key!='calibration_fraction':result.extend((flag,str(value)))
    return result
