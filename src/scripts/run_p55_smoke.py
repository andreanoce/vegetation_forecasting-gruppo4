import argparse
import os
from pathlib import Path
import sys
import time

import numpy as np

from src.evaluation.artifact_validation import check_prediction
from src.modeling.checkpoints import load_fixed_checkpoint
from src.protocol.inputs import INTERNAL, prepare_scaler
from src.core.artifacts import read_json, sha256, write_json
from src.core.identity import code_identity
from src.core.paths import output_path
from src.core.runtime import run_child
from src.core.validation import require
from src.protocol.experiment_manifest import MANIFEST_SHA256, SUBSET_SEED
from src.config import PROJECT_ROOT, DATA_DIR

CASES=(('C','cnn_grud','none'),('T','tft','none'),('G','gru_compact','none'),
       ('A1','cnn_grud','no_decay'),('A2','tft','no_attention'),
       ('A3_debug','gru_compact','no_calendar'),('A4_debug','gru_compact','no_future_weather'))


def command(a, folder, model, ablation, scaler):
    """Comando di training per un caso dello smoke test."""
    return [sys.executable,'-m','src.scripts.train','--mode','train','--model',model,
            '--ablation',ablation,'--fixed-manifest','--fixed-budget','--epochs','1',
            '--seed','42','--limit',str(a.limit),'--batch',str(a.batch),'--val-batch',str(a.val_batch),
            '--device',a.device,'--lr','.001','--wd','.0001','--dropout','.1',
            '--scaler-path',str(scaler),'--run-dir',str(folder)]


def verify_case(folder, model, ablation, a, scaler, code):
    """Verifica checkpoint e report di un caso."""
    ckpath=folder/'best.pt';ck=load_fixed_checkpoint(ckpath);args=ck['args']
    require(ck['name']==model and ck['debug'] and args['ablation']==ablation and args['fixed_budget']
            and args['epochs']==1 and args['seed']==42 and args['limit']==a.limit and args['batch']==a.batch
            and args['val_batch']==a.val_batch and ck['scaler']==scaler and ck['code']['code_sha256']==code,
            'Ricetta/scaler/codice del checkpoint non coerenti.')
    require(sha256(folder/'split_manifest.json')==MANIFEST_SHA256,'Manifest run diverso.')
    prov=ck['provenance'];require(prov['experiment_manifest']=={'sha256':MANIFEST_SHA256,'subset_seed':SUBSET_SEED},'Manifest checkpoint diverso.')
    require(read_json(folder/'calibration_reserved.json')==prov['calibration_reserved'],'Reservation diversa.')
    h=read_json(folder/'history.json');require(len(h)==1 and ck['epoch']==1,'Numero epoche diverso.')
    row=h[0];tr=row['train'];n=prov['train']['n_windows'];steps=(n+a.batch-1)//a.batch
    require(row['fixed_budget'] and row['lr']==row['lr_used']==.001 and tr['optimizer_steps']==steps
            and tr['skipped_batches']==0 and row['selection_reduction']=='equal','Budget, LR o optimizer steps non coerenti.')
    require(set(row['validation'])==set(INTERNAL) and all(v['optimizer_steps']==v['skipped_batches']==0 for v in row['validation'].values()),'Validation non coerente.')
    records={}
    for split in INTERNAL:
        pre=folder/f'{model}_{split}'
        report=read_json(str(pre)+'_metrics.json');meta=report['metadata']
        require(meta['data']==prov['validation'][split] and meta['scaler']==scaler and meta['checkpoint']['sha256']==sha256(ckpath)
                and meta['code']['code_sha256']==code and meta['device'].split(':')[0]==a.device,'Report non coerente.')
        records[split]=check_prediction(str(pre)+'_predictions.npz',prov['validation'][split],report,allow_legacy=False)
    return ck,records,row


def same_record(x,y,*,pred=False):
    """Verifica che due record di popolazione coincidano."""
    require(x[0]==y[0] and np.array_equal(x[1],y[1],equal_nan=True) and np.array_equal(x[2],y[2]),'Popolazioni non appaiate.')
    if pred:require(np.array_equal(x[3],y[3]),'Quantili diversi al reload.')


def main(argv=None):
    """Esegue lo smoke test su modelli e ablation."""
    p=argparse.ArgumentParser(description=__doc__,allow_abbrev=False);p.add_argument('--scaler-path',type=Path,required=True);p.add_argument('--run-dir',type=Path,required=True)
    p.add_argument('--device',choices=('cpu','mps','cuda'),default='mps');p.add_argument('--limit',type=int,default=128);p.add_argument('--batch',type=int,default=8);p.add_argument('--val-batch',type=int,default=8)
    p.add_argument('--dry-run',action='store_true');a=p.parse_args(argv)
    if min(a.limit,a.batch,a.val_batch)<=0 or a.limit>2048:p.error('Solo smoke, limit 1..2048, batch positivi.')
    root=output_path(a.run_dir,DATA_DIR);scaler_path=root/'scaler.json';commands={i:command(a,root/i,m,ab,scaler_path) for i,m,ab in CASES}
    if a.dry_run:
        import json
        print(json.dumps(commands,indent=2));return
    root.mkdir(parents=True,exist_ok=False)
    code=code_identity();state=dict(schema='greenearthnet.p55_smoke.v1',status='running',debug=True,scope='internal_only',code=code,runner_sha256=sha256(Path(__file__)),manifest_sha256=MANIFEST_SHA256,limit=a.limit,device=a.device,batch=a.batch,val_batch=a.val_batch,records={i:dict(status='pending',command=commands[i]) for i,_,_ in CASES})
    write_json(root/'session.json',state)
    reference=None
    try:
        scaler,_=prepare_scaler(a.scaler_path);scaler.to_json(scaler_path);stats=scaler.to_dict();state['scaler_sha256']=sha256(scaler_path)
        for i,m,ab in CASES:
            rec=state['records'][i];rec['status']='running';write_json(root/'session.json',state);t0=time.perf_counter()
            try:
                run_child(commands[i],PROJECT_ROOT)
                ck,records,row=verify_case(root/i,m,ab,a,stats,code['code_sha256'])
                if reference is None:reference=(ck['provenance'],records)
                else:
                    require(ck['provenance']==reference[0],'Fit/selection/reservation diversi fra varianti.')
                    for split in INTERNAL:same_record(reference[1][split],records[split])
                # Tutte le ricette vengono ricostruite realmente dal checkpoint.
                reload=root/(i+'_reload');run_child([sys.executable,'-m','src.scripts.train','--mode','eval','--split','train_val','--ckpt',str(root/i/'best.pt'),'--device',a.device,'--val-batch',str(a.val_batch),'--run-dir',str(reload)],PROJECT_ROOT)
                prefix=reload/f'{m}_train_val';report=read_json(str(prefix)+'_metrics.json')
                same_record(records['train_val'],check_prediction(str(prefix)+'_predictions.npz',ck['provenance']['validation']['train_val'],report,allow_legacy=False),pred=True)
                require(report['metadata']['checkpoint']['sha256']==sha256(root/i/'best.pt'),'Reload da checkpoint diverso.')
                rec.update(status='verified',checkpoint_sha256=sha256(root/i/'best.pt'),n_parameters=row['n_parameters'],n_trainable_parameters=row['n_trainable_parameters'],optimizer_steps=row['train']['optimizer_steps'],reload_exact=True,elapsed_sec=time.perf_counter()-t0)
                print(f'OK {i}: {m}/{ab}, {rec["n_trainable_parameters"]}/{rec["n_parameters"]} parametri attivi/totali, {rec["optimizer_steps"]} step; reload esatto.',flush=True)
            except BaseException:
                rec['status']='failed';raise
            finally:write_json(root/'session.json',state)
        state['status']='completed'
    except BaseException as e:
        state.update(status='failed',error=f'{type(e).__name__}: {e}');raise
    finally:write_json(root/'session.json',state)
    print('VALIDAZIONE P.5.5: 7 ricette debug, fit/selection appaiati, budget fisso e reload esatti. Nessun ranking o evaluation ufficiale.')

if __name__=='__main__':main()
