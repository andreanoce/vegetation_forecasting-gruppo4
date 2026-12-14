from __future__ import annotations

import argparse
import math
import os
from pathlib import Path
import sys

if __name__=='__main__':os.environ['PYTORCH_ENABLE_MPS_FALLBACK']='0'
import numpy as np
import pandas as pd
from src.protocol import final_protocol as f
from src.protocol.campaign_gates import M5_ORDER, ORDER_LOCK, SELECTION_STARTED
from src.protocol.campaign_design import passes, score
from src.modeling.checkpoints import load_fixed_checkpoint
from src.core.artifacts import read_json, sha256, write_json
from src.core.paths import output_path, paths_overlap
from src.core.validation import require
from src.config import DATA_DIR
from src.evaluation.ridge import hash_ids
from src.evaluation.report_schema import METRIC_SCHEMA
from src.protocol.campaign import verify_completed_campaign, open_campaign, Evidence, root_path, exclusive, run_attempt, SUMMARY
from src.evaluation.advanced_sessions import verify_record
from src.protocol.inputs import INTERNAL

VARIANTS=('fine_tuned','general_matched','from_scratch')
MODELS=('general',*VARIANTS)


def m5_eligible(rows,pops,p):
    """Climi ammissibili per lo stage M5."""
    cfg=next(s for s in p['stages'] if s['id']=='M5');out={}
    for climate in cfg['climates']:
        rs=[r for r in rows if r['climate']==climate]
        areas={r['area'] for r in rs};csv={(r['area'],r['csv']) for r in rs}
        counts=[int((pops[s]['climate']==climate).sum()) for s in INTERNAL]
        require(len(rs)>=cfg['min_fit_windows'] and len(areas)>=cfg['min_fit_areas'] and len(csv)>=cfg['min_fit_csv_groups']
                and min(counts)>0,f'Supporto insufficiente per classe {climate}; non modificare le reservation.')
        out[climate]=dict(fit=len(rs),fit_areas=len(areas),fit_csv_groups=len(csv),selection=counts[0])
    return out


def recipe(summary,climate,seed,eligible,p):
    """Ricetta di un run M5 per clima e seed."""
    cfg=next(s for s in p['stages'] if s['id']=='M5')
    require('cnn_grud' in summary['finalists'] and climate in eligible and seed in (42,43,44),'M5 non ammissibile.')
    return dict(id=f'{climate}_seed{seed}',stage='M5',climate=climate,seed=seed,epochs=cfg['epochs'],lr=cfg['lr'],wd=cfg['weight_decay'],
                parent=str(Path(summary['finalists']['cnn_grud'][str(seed)])/'best.pt'),support=eligible[climate])


def cmd(path,r,evidence):
    """Comando per lanciare il fine-tuning di un run M5."""
    return [sys.executable,'-m','src.scripts.finetune','--base-ckpt',r['parent'],'--climate',r['climate'],'--seed',str(r['seed']),
            '--epochs',str(r['epochs']),'--lr',str(r['lr']),'--wd',str(r['wd']),'--device',evidence.c['device'],
            '--batch',str(evidence.c['batch']),'--val-batch',str(evidence.c['val_batch']),'--limit','0','--run-dir',str(path)]


def subset_population(pop,climate,same):
    """Sottoinsieme della popolazione dentro o fuori un clima."""
    select=(pop['climate']==climate)==same
    out={k:v[select] for k,v in pop.items() if isinstance(v,np.ndarray)}
    out['provenance']=dict(pop['provenance'],n_windows=len(out['ids']),ids_sha256=hash_ids(out['ids']))
    return out


def verify_run(folder,r,evidence):
    """Verifica un run M5 completato."""
    c=evidence.c;stats,pops,roles,rows=evidence.populations(0);parent=f.external_file(r['parent']);base=load_fixed_checkpoint(parent)
    require(base['args']['seed']==r['seed'] and base['name']=='cnn_grud' and not base['debug'],'Parent M5 non conforme.')
    info=read_json(folder/'finetune.json');settings=info['settings'];n=r['support']['fit'];steps=math.ceil(n/c['batch'])*r['epochs']
    expected={k:r[k] for k in ('climate','seed','epochs','lr','wd')}|dict(batch=c['batch'],val_batch=c['val_batch'],device=c['device'],limit=0,freeze_encoder=False)
    require(all(settings.get(k)==v for k,v in expected.items()) and Path(settings['base_ckpt']).resolve()==parent and
            info['parent_sha256']==sha256(parent) and info['n_windows_per_variant']==n and
            info['optimizer_steps']==dict.fromkeys(VARIANTS,steps) and not info['empty_groups'], 'Budget/parent M5 incoerente.')
    class_pop={s:subset_population(p,r['climate'],True) for s,p in pops.items()}
    other_pop={s:subset_population(p,r['climate'],False) for s,p in pops.items()}
    require(info['eligible_counts'][r['climate']]==[n,*[class_pop[s]['provenance']['n_windows'] for s in INTERNAL]],'Conteggi M5 non conformi.')
    all_ids=np.asarray(['train_multi_output_clear_sky/'+x['pos'] for x in rows]);sp=np.asarray([x['climate']==r['climate'] for x in rows])
    require(int(sp.sum())==n,'Fit di classe diverso.')
    matched=sorted(np.random.default_rng(r['seed']+1).choice(len(rows),n,replace=False).tolist())
    fit={name:dict(roles['fit'],n_windows=n,ids_sha256=hash_ids(all_ids[matched] if name=='general_matched' else all_ids[sp])) for name in VARIANTS}
    pins=f.pin_external([folder/'finetune.json',folder/'comparison.csv',folder/'comparison_macro.csv',parent]);ckpaths={'general':parent}
    for name in VARIANTS:
        cp=folder/f'{name}.pt';ck=load_fixed_checkpoint(cp);ft=ck['provenance']['finetuning'];hist=read_json(folder/f'{name}_history.json')
        require(ck['name']=='cnn_grud' and not ck['debug'] and ck['code']['code_sha256']==c['identity']['code_sha256'] and ck['scaler']==stats
                and ck['provenance']['train']==fit[name] and ck['provenance']['validation']=={s:class_pop[s]['provenance'] for s in INTERNAL},'Checkpoint M5 non appaiato.')
        require(ft['variant']==name and ft['climate']==r['climate'] and ft['seed']==r['seed'] and ft['parent_sha256']==sha256(parent)
                and ft['optimizer_steps']==steps and not ft['freeze_encoder_weights'] and ft['parent_fit']==base['provenance']['train']
                and ft['parent_selection']==base['provenance']['validation'] and ft['parent_calibration_reserved']==base['provenance']['calibration_reserved'], 'Provenienza M5 non valida.')
        require(ck['args']['ablation']==base['args']['ablation'] and ck['epoch']==r['epochs'] and len(hist)==r['epochs'],'Ricetta M5 diversa.')
        for i,row in enumerate(hist,1):
            tr=row['train'];require(row['epoch']==i and row['lr']==r['lr'] and row['optimizer_steps']==i*steps//r['epochs']
                       and tr['optimizer_steps']==steps//r['epochs'] and tr['n_valid']==9*n and tr['skipped_batches']==0,'History M5 non conforme.')
        ckpaths[name]=cp;pins.update(f.pin_external([cp,folder/f'{name}_history.json']))
    class_scores={name:{} for name in MODELS};rows_out=[]
    for label,group in [('class',class_pop),('other',other_pop)]:
        for s,pop in group.items():
            for name in MODELS:
                pred,report,ev=verify_record(folder,name,s+'_'+label,pop,stats,c['identity']['code_sha256'],sha256(ckpaths[name]),roles['fit'],allow_legacy=False)
                require(report['metadata']['device'].split(':')[0]==c['device'],'Backend M5 non conforme.')
                pins.update(ev);pins.update(f.pin_external([folder/f'{name}_{s}_{label}_metrics.csv']))
                wis=float(report['overall']['wis']);mae=float(report['overall']['mae'])
                rows_out.append(dict(climate=r['climate'],seed=r['seed'],group=label,split=s,model=name,n_valid=int(report['overall']['n_valid']),wis=wis,mae=mae,metric_schema=METRIC_SCHEMA))
                if label=='class':class_scores[name]['wis_val']=wis
    f.check_external(pins)
    return dict(recipe=r,run_dir=str(folder),steps_per_variant=steps,trained_variants=len(VARIANTS),class_scores=class_scores,metrics=rows_out),pins


def execute(campaign,out,*,execute_m5=False,retry_reason=None):
    """Esegue lo stage M5."""
    require(execute_m5,'M5 opzionale richiede consenso esplicito, prima del freeze.')
    root = root_path(campaign)
    with exclusive(root, lock_name=ORDER_LOCK):
        require(not (root / SELECTION_STARTED).exists(), 'M5 bloccato: freeze di selezione già avviato.')
        return _execute_before_selection(root, out, retry_reason=retry_reason)


def _execute_before_selection(root, out, *, retry_reason):
    """Esegue i run M5 prima del freeze della selezione."""
    summary=verify_completed_campaign(root/SUMMARY);c,p=open_campaign(root)
    require('cnn_grud' in summary['finalists'],'CNN-GRU-D non finalista: M5 non previsto.')
    out=Path(out).expanduser().resolve()
    require(not paths_overlap(out, root), 'M5 deve essere separata dalla campagna M0-M4.')
    out = output_path(out, DATA_DIR, allow_existing=True)
    state_path = root / M5_ORDER
    state = dict(campaign_sha256=sha256(root / SUMMARY), run_dir=str(out), status='running')
    if not out.exists():
        out.mkdir(parents=True, exist_ok=False)
    if state_path.exists():
        prior = read_json(state_path)
        require(all(prior.get(k) == state[k] for k in ('campaign_sha256', 'run_dir'))
                and prior.get('status') in ('running', 'completed'), 'M5 già registrato con un’altra destinazione.')
        if prior['status'] == 'completed':
            f.check_external({str(out / 'm5_summary.json'): prior['summary_sha256']})
            return
    else:
        require(not any(out.iterdir()), 'La registrazione M5 richiede una directory vuota.')
        write_json(state_path, state)
    out=root_path(out);evidence=Evidence(root,c);_,pops,_,rows=evidence.populations(0)
    eligible=m5_eligible(rows,pops,p);meta=dict(schema='greenearthnet.m5.v2',metric_schema=METRIC_SCHEMA,scope='internal_only',campaign=str(root/SUMMARY),campaign_sha256=sha256(root/SUMMARY),identity=c['identity'],eligible=eligible)
    with exclusive(out):
        if (out/'m5.json').exists():require(read_json(out/'m5.json')==meta,'M5 gia associata a una campagna diversa.')
        else:
            require({x.name for x in out.iterdir()} <= {'.campaign.lock', 'recovery'},
                    'Directory M5 non vuota e senza registro.')
            write_json(out/'m5.json',meta)
        records=[];pins=f.pin_external([out/'m5.json',root/SUMMARY]);decisions={}
        for climate in eligible:
            r=recipe(summary,climate,42,eligible,p)
            result,ev=run_attempt(out,r,evidence,execute=True,retry_reason=retry_reason,verifier=verify_run,command_builder=cmd)
            records.append(result);pins.update(ev);s=result['class_scores'];cfg=p['selection']
            advance=all(passes(s['fine_tuned'],s[ref],cfg['min_relative_ablation_gain'],cfg['max_relative_ablation_split_wis_degradation']) for ref in ('general','general_matched'))
            decisions[climate]=advance
            if advance:
                for seed in (43,44):
                    result,ev=run_attempt(out,recipe(summary,climate,seed,eligible,p),evidence,execute=True,retry_reason=retry_reason,verifier=verify_run,command_builder=cmd)
                    records.append(result);pins.update(ev)
        trained=sum(r['trained_variants'] for r in records);steps=sum(r['steps_per_variant']*r['trained_variants'] for r in records)
        require(trained<=p['budget']['optional_ft_runs_max'] and steps<=p['budget']['optional_ft_steps_max'][str(c['batch'])],'Cap M5 superato.')
        table=out/'comparison.csv';payload=pd.DataFrame([x for r in records for x in r['metrics']]).to_csv(index=False).encode()
        if table.exists():require(table.read_bytes()==payload,'Tabella M5 alterata.')
        else:table.write_bytes(payload)
        pins.update(f.pin_external([table]));f.check_external(pins)
        final=dict(meta,status='completed_internal',decisions=decisions,trained_variants=trained,optimizer_steps=steps,inputs=pins,records=records)
        path=out/'m5_summary.json'
        if path.exists():require(read_json(path)==final,'Summary M5 alterato.')
        else:write_json(path,final)
        write_json(state_path, dict(state, status='completed', summary_sha256=sha256(path)))
    print('M5 completata come analisi interna prima del freeze di selezione.')


def main():
    """Legge gli argomenti e avvia M5."""
    p=argparse.ArgumentParser(description=__doc__,allow_abbrev=False);p.add_argument('--campaign',required=True,type=Path);p.add_argument('--run-dir',required=True,type=Path)
    p.add_argument('--execute-m5',action='store_true');p.add_argument('--retry-reason');a=p.parse_args();execute(a.campaign,a.run_dir,execute_m5=a.execute_m5,retry_reason=a.retry_reason)

if __name__=='__main__':main()
