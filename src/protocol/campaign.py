"""Esecuzione, verifica e ricevute della campagna interna M0–M4."""
from __future__ import annotations
import math
from pathlib import Path
import subprocess
import sys
import time
import numpy as np
import pandas as pd
import torch
from src.protocol import final_protocol as f
from src.protocol.campaign_gates import WIS_RATIFICATION, check_wis_ratification, ensure_wis_ratification, wis_template
from src.protocol.session_recovery import exclusive, interruption_evidence
from src.protocol.campaign_design import (STAGES, stage_recipes, finalist_statistics, score,
                                      training_args, training_command, promote_m2, winners_m3)
from src.modeling.checkpoints import load_fixed_checkpoint
from src.modeling.ensemble import combine_raw_predictions
from src.protocol.inputs import INTERNAL, prepare_scaler
from src.core.artifacts import read_json, sha256, write_json, write_bytes_atomic
from src.core.paths import output_path, paths_overlap
from src.core.runtime import run_child, select_device
from src.protocol.runtime_identity import runtime_identity, runtime_compatible
from src.core.validation import require
from src.protocol.experiment_manifest import (
    MANIFEST_PATH, MANIFEST_SHA256, PLAN_SHA256, SUBSET_SEED,
    load_plan as plan, require_full_fit_support,
)
from src.config import PROJECT_ROOT, DATA_DIR, resolve_dataset_folder
from src.evaluation.advanced_sessions import load_populations, verify_record
from src.evaluation.endpoints import RIDGE_NAMES
from src.evaluation.advanced_metrics import summarize, paired_area_bootstrap
from src.evaluation.report_schema import METRIC_SCHEMA

# Costanti di schema e nomi canonici degli artefatti prodotti dalla campagna.
SCHEMA='greenearthnet.campaign.v2'
SUMMARY_SCHEMA='greenearthnet.campaign_summary.v2'
SUMMARY='campaign_summary.json'
STAGE_FILE='stage.json'
METRIC_FILES=('run_scores.csv','finalist_seeds.csv','selection_metrics.csv','selection_area_stats.csv',
              'selection_paired_bootstrap.csv','selection_comparison.csv')


def root_path(path):
    # Risolve la cartella radice della campagna verificando che esista e non si sovrapponga a DATA.
    root=Path(path).expanduser().resolve()
    data=Path(DATA_DIR).resolve()
    require(root.is_dir() and not paths_overlap(root, data), 'Campagna non valida o sovrapposta a DATA.')
    return root


def init(root, scaler_path, device, batch, *, smoke=False):
    """Solo metadati e scaler; nessun addestramento o scelta."""
    # Carica il piano ufficiale, verifica identità del codice, backend hardware e dimensione del batch.
    p=plan();identity=f.protocol_identity(clean=not smoke)
    require(device in ('cpu','mps','cuda'),'Backend esplicito richiesto.')
    select_device(device)
    require(batch in ((8,) if smoke else (p['common']['batch_preferred'],p['common']['batch_fallback_all_runs'])), 'Batch non conforme al piano.')
    # Carica lo scaler fit-only sorgente e crea la nuova directory della campagna fuori da DATA.
    scaler_path=f.external_file(scaler_path);scaler,_=prepare_scaler(scaler_path)
    root=output_path(root,DATA_DIR)
    require(not scaler_path.is_relative_to(root),'Scaler sorgente sovrapposto alla campagna.')
    root.mkdir(parents=True,exist_ok=False)
    scaler.to_json(root/'scaler.json')
    # Scrive campaign.json sigillando schema, identità di codice/runtime, manifest, iperparametri comuni e hash dello scaler.
    c=dict(schema=SCHEMA,metric_schema=METRIC_SCHEMA,scope='internal_only',debug=bool(smoke),identity=identity,runtime=runtime_identity(device),
           manifest_sha256=MANIFEST_SHA256,subset_seed=SUBSET_SEED,device=device,batch=batch,
           val_batch=8 if smoke else p['common']['val_batch'],scaler_sha256=sha256(root/'scaler.json'))
    write_json(root/'campaign.json',c)
    print('Campagna inizializzata (solo metadata/scaler):',root,flush=True)
    return root


def open_campaign(root):
    # Riapre una campagna esistente verificando schema, manifest, identità codice, ricetta, compatibilità runtime e integrità scaler.
    c=read_json(root/'campaign.json');p=plan()
    require(c.get('schema')==SCHEMA and c.get('metric_schema')==METRIC_SCHEMA and c['scope']=='internal_only' and type(c['debug']) is bool
            and c['manifest_sha256']==MANIFEST_SHA256 and c['subset_seed']==SUBSET_SEED,'Campagna incompatibile.')
    require(c['identity']==f.protocol_identity(clean=not c['debug']),
            'Codice o commit modificati dopo init; non mescolare le campagne.')
    require(c['device'] in ('cpu','mps','cuda') and c['batch'] in ((8,) if c['debug'] else (128,256))
            and c['val_batch']==(8 if c['debug'] else p['common']['val_batch']), 'Ricetta comune non conforme.')
    require(runtime_compatible(c['runtime'], runtime_identity(c['device'])),
            'Runtime scientifico incompatibile con init.')
    require(sha256(root/'scaler.json')==c['scaler_sha256'], 'Scaler campagna alterato.')
    return c,p


def expected_metadata(manifest, limit):
    """Hash dei subset ordinati dai soli JSON. Nessuna lettura numerica del fit/calibration."""
    # Ricostruisce dai soli metadati JSON le partizioni attese (fit, selection, calibration) con eventuale subsampling di debug.
    from src.protocol.manifest_builder import rows, describe
    from src.preprocessing.splitting import SplitPolicy
    rs,_,_,digest=rows(resolve_dataset_folder('train'),SplitPolicy())
    require(digest==manifest['metadata_sha256'],'Metadata snapshot diversa.')
    roles={k:[r for r in rs if r['part']==k] for k in ('fit','selection','calibration')}
    info={}; selected={}
    for role,records in roles.items():
        require(describe(records)==manifest['partitions'][role],f'Ruolo {role} diverso dal manifest.')
        # Per debug (limit > 0) usa `limit` su fit e `max(1, limit // 4)` su selection e calibration con SUBSET_SEED fisso.
        n=limit if role=='fit' else max(1,limit//4) if limit else 0
        if n and n<len(records):
            idx=sorted(np.random.default_rng(SUBSET_SEED).choice(len(records),n,replace=False).tolist())
            records=[records[i] for i in idx]
        d=describe(records);record=f.expected_provenance(manifest,role)
        record.update(n_windows=d['n_windows'],ids_sha256=d['ids_sha256'])
        if role=='calibration':record['areas']=d['areas']
        info[role]=record;selected[role]=records
    return info, selected['fit']


class Evidence:
    # Cache pigra (indicizzata per `limit`) delle popolazioni di selection e delle provenienze attese della campagna.
    def __init__(self,root,c):
        self.root=root;self.c=c;self.manifest=f.load_manifest();self.cache={}
    def populations(self,limit):
        # Carica una sola volta per ogni `limit` lo scaler, le popolazioni di selection e i metadati attesi, verificandone l'uguaglianza.
        if limit not in self.cache:
            stats,pops=load_populations(self.root/'scaler.json',limit)
            roles,fit_rows=expected_metadata(self.manifest,limit)
            for s,pop in pops.items():require(pop['provenance']==roles['selection'],'Selection non canonica.')
            self.cache[limit]=stats,pops,roles,fit_rows
        return self.cache[limit]


def verify_history(ck, history, recipe, campaign, roles, pops, nparams, nactive):
    """Replica plateau/early stopping e controlla passi, epoche, supporti e LR."""
    # Verifica che il numero di epoche registrate rispetti il massimo della ricetta e, se budget fisso, coincida esattamente.
    require(isinstance(history,list) and 1<=len(history)<=recipe['epochs'], 'History mancante o troppo lunga.')
    require(not recipe['fixed_budget'] or len(history)==recipe['epochs'],'Budget fisso interrotto.')
    steps=math.ceil(roles['fit']['n_windows']/campaign['batch']);lr=recipe['lr'];bad=0;best=math.inf;best_row=None
    # Stessa versione PyTorch e stessi default scheduler del trainer, senza training reale.
    dummy=torch.nn.Parameter(torch.zeros(1));opt=torch.optim.AdamW([dummy],lr=lr,weight_decay=recipe['wd'])
    scheduler=None if recipe['fixed_budget'] else torch.optim.lr_scheduler.ReduceLROnPlateau(opt,mode='min',factor=recipe['lr_factor'],patience=recipe['lr_patience'])
    # Scorre tutte le epoche verificando supporto, optimizer steps, batch saltati, finitezza, loss di selection, LR ed early stopping.
    for i,row in enumerate(history,1):
        tr=row['train'];va=row['validation']
        require(row['epoch']==i and set(va)==set(INTERNAL) and row['selection_reduction']=='equal'
                and row['fixed_budget']==recipe['fixed_budget'] and row['n_parameters']==nparams and row['n_trainable_parameters']==nactive,
                'History/parametri incoerenti.')
        require_full_fit_support(tr['n_valid'], roles['fit']['n_windows'])
        require(tr['optimizer_steps']==steps and tr['skipped_batches']==0,
                'Budget fit non appaiato.')
        for s,v in va.items():
            require(v['optimizer_steps']==0 and v['n_valid']==int(pops[s]['valid'].sum()) and v['skipped_batches']==0,
                    'Budget selection non appaiato.')
        require(all(math.isfinite(float(z)) and z>=0 for r in [tr,*va.values()] for z in (r['seconds'],r['loss'])),
                'Tempo/loss non valido.')
        loss=sum(v['loss'] for v in va.values())/len(INTERNAL)
        require(math.isclose(row['selection_loss'],loss,rel_tol=1e-12,abs_tol=1e-15) and row['lr_used']==opt.param_groups[0]['lr'],
                'Loss/LR incoerenti.')
        if scheduler:scheduler.step(row['selection_loss'])
        require(row['lr']==opt.param_groups[0]['lr'],'Scheduler non coerente.')
        if row['selection_loss']<best:best=row['selection_loss'];best_row=row;bad=0
        else:bad+=1
        if not recipe['fixed_budget'] and bad>=recipe['patience']:
            require(i==len(history),'History prosegue oltre early stopping.')
    # Controlla che il training non sia stato interrotto prematuramente e che il checkpoint coincida con l'epoca migliore.
    require(len(history)==recipe['epochs'] or (not recipe['fixed_budget'] and bad>=recipe['patience']), 'Training terminato prematuramente.')
    require(ck['epoch']==best_row['epoch'] and ck['validation']==best_row,'Checkpoint non corrisponde al best epoch.')
    return dict(epochs=len(history),steps=steps*len(history),train_seconds=sum(r['train']['seconds'] for r in history),
                validation_seconds=sum(v['seconds'] for r in history for v in r['validation'].values()),
                best_epoch=best_row['epoch'],n_parameters=nparams,n_trainable_parameters=nactive)


def verify_neural_forward(model, scaler, dataset, device, batch, ids, expected):
    """Riesegue il forward sulla selection usando il modello ricaricato, senza loss."""
    # Verifica opzionale di replay: ricalcola le predizioni del checkpoint sulla selection e controlla la tolleranza numerica.
    from src.evaluation.evaluator import evaluate_model
    from src.preprocessing.contracts import make_loader

    report = evaluate_model(model, make_loader(dataset, batch), scaler=scaler, device=device,
                            inference_only=True, return_predictions=True)
    observed = report['predictions']
    require(np.array_equal(observed['sample_ids'], ids), 'Replay neurale: ID diversi dalla selection.')
    pred = observed['y_pred']
    require(pred.shape == expected.shape and np.allclose(pred, expected, rtol=2e-5, atol=2e-6),
            'Replay neurale: predizioni diverse dal checkpoint.')


def verify_neural(folder, recipe, evidence):
    # Verifica completa di un run neurale: checkpoint, identità codice, ricetta, provenienza, pesi, history, report e baseline.
    from src.modeling.training import load_checkpoint
    from src.evaluation.baselines import ProbabilisticPersistenceBaseline
    c=evidence.c;stats,pops,roles,_=evidence.populations(recipe['limit']);model_name=recipe['model'];ckpath=folder/'best.pt'
    # 1) Carica il checkpoint fisso e ne controlla metadati, identità del codice, ricetta di training e provenienza.
    ck=load_fixed_checkpoint(ckpath);f.require_general_checkpoint(ck)
    require(ck['name']==model_name and ck['debug']==bool(recipe['limit']) and ck['scaler']==stats
            and ck['code']['code_sha256']==c['identity']['code_sha256'] and ck['code']['commit']==c['identity']['commit']
            and (c['debug'] or ck['code']['dirty'] is False),'Checkpoint/code/scaler non conforme.')
    require(all(ck['args'].get(k)==v for k,v in training_args(recipe,c).items()),'Ricetta checkpoint non conforme.')
    require(ck['provenance']==dict(train=roles['fit'],validation={s:roles['selection'] for s in INTERNAL},
                                  calibration_reserved={s:roles['calibration'] for s in INTERNAL},
                                  experiment_manifest=dict(sha256=MANIFEST_SHA256,subset_seed=SUBSET_SEED)), 'Provenienza checkpoint non conforme.')
    require(sha256(folder/'split_manifest.json')==MANIFEST_SHA256 and read_json(folder/'scaler.json')==stats and
            read_json(folder/'calibration_reserved.json')==ck['provenance']['calibration_reserved'], 'Artefatti checkpoint incoerenti.')
    # 2) Istanzia il modello per verificare finitezza di tutti i pesi, conta dei parametri ed eventuale replay del forward.
    model,sc,loaded=load_checkpoint(ckpath,'cpu')
    require(sc.to_dict()==stats and all(torch.isfinite(v).all() for v in model.state_dict().values() if v.is_floating_point()),'Pesi/scaler non validi.')
    nparams=sum(p.numel() for p in model.parameters());nactive=sum(p.numel() for p in model.parameters() if p.requires_grad)
    replay = getattr(evidence, 'replay_neural', False)
    if replay:
        from src.protocol.advanced_protocol import reconstruct_validation
        device = select_device(c['device'])
        model.to(device)
        datasets, reserved = reconstruct_validation(sc, ck['args'], ck['provenance']['validation'],
                                                     ck['provenance']['calibration_reserved'])
        del reserved
    else:
        del model,sc,loaded
    # 3) Verifica la history di addestramento e registra gli hash di tutti gli artefatti principali del run.
    result=verify_history(ck,read_json(folder/'history.json'),recipe,c,roles,pops,nparams,nactive)
    pins=f.pin_external(folder/x for x in ('best.pt','history.json','scaler.json','split_manifest.json','calibration_reserved.json','comparison.csv','comparison_macro.csv'))
    names=[model_name]
    # 4) Se la ricetta include le baseline di persistenza, verifica anche persistence_prob.json.
    if recipe['baselines']:
        names+=list(f.BASELINES[:2]);pp=folder/'persistence_prob.json'
        pm=ProbabilisticPersistenceBaseline.load(pp)
        require(pm.fit_provenance==roles['fit'] and pm.n_fit_samples==roles['fit']['n_windows'] and pm.is_fitted
                and np.array_equal(pm.fallback_values.detach().cpu().numpy(),np.asarray(stats['target_mean'],dtype=np.float32)), 'Baseline fit/scaler diverso.')
        pins.update(f.pin_external([pp]))
    # 5) Verifica record di predizione/metriche su selection per il modello neurale e per eventuali baseline.
    for s,pop in pops.items():
        for name in names:
            pred,report,ev=verify_record(folder,name,s,pop,stats,c['identity']['code_sha256'],pins[str(ckpath)],roles['fit'],allow_legacy=False)
            require(report['metadata']['device'].split(':')[0]==c['device'],'Backend report non conforme.')
            pins.update(ev);pins.update(f.pin_external([folder/f'{name}_{s}_metrics.csv']))
            if name==model_name:
                if replay:
                    verify_neural_forward(model, sc, datasets[s], device, c['val_batch'], pop['ids'], pred)
                if recipe['stage']!='M0':
                    result['wis_val']=float(report['overall']['wis']);result['mae_val']=float(report['overall']['mae'])
            elif name=='persistence':
                # Ricostruisce e controlla bit-a-bit la persistenza deterministica.
                anchor=np.where(np.isfinite(pop['last']),pop['last'],np.asarray(stats['target_mean'],dtype=np.float32))
                require(np.array_equal(pred,np.broadcast_to(anchor[:,None,:,None],pred.shape)),'Persistenza non riproducibile.')
            elif name=='persistence_prob':
                # Ricostruisce e controlla i quantili empirici della persistenza probabilistica.
                anchor=np.where(np.isfinite(pop['last']),pop['last'],np.asarray(stats['target_mean'],dtype=np.float32))
                expected=anchor[:,None,:,None]+pm.residual_quantiles.detach().cpu().numpy()[None]
                require(np.allclose(pred,expected,rtol=1e-7,atol=1e-8),'Quantili persistenza non riproducibili.')
    if recipe['baselines']:
        result['persistence_prob_sha256']=pins[str(folder/'persistence_prob.json')]
    # 6) Completa il record del run, valida il punteggio WIS e ricontrolla tutti gli hash.
    result.update(recipe=recipe,run_dir=str(folder),memory_peak_bytes=None,
                  train_windows_per_sec=(roles['fit']['n_windows']*result['epochs']/result['train_seconds']
                                         if result['train_seconds']>0 else None))
    if recipe['stage']!='M0':score(result)
    f.check_external(pins)
    return result,pins


def verify_ridge_run(folder,limit,evidence):
    # Verifica un run Ridge: integrità interna, identità runner/codice, corrispondenza esatta dei fold OOF spaziali e report su selection.
    from src.evaluation.ridge_runner import runner_sha256
    from src.evaluation.ridge_verification import verify
    from src.evaluation.ridge import spatial_folds, hash_ids
    c=evidence.c;stats,pops,roles,fit_rows=evidence.populations(limit)
    st,ck,_=verify(folder)
    require(st['scope']=='internal_only' and st['debug']==ck['debug']==bool(limit) and ck['limit']==limit and
            ck['scaler']==stats and ck['fit']==roles['fit'] and ck['code_sha256']==c['identity']['code_sha256'] and
            ck['runner_sha256']==runner_sha256(),'Ridge non appaiata al protocollo.')
    # Ricalcola i fold spaziali OOF dai metadati del fit e verifica che coincidano esattamente con quelli salvati in ridge.json.
    ids=np.asarray(['train_multi_output_clear_sky/'+r['pos'] for r in fit_rows]);areas=np.asarray([r['area'] for r in fit_rows]);folds=[]
    for i,te in enumerate(spatial_folds(areas),1):
        tr=~te;folds.append(dict(fold=i,n_train=int(tr.sum()),n_test=int(te.sum()),train_areas=sorted(set(areas[tr])),
                                  test_areas=sorted(set(areas[te])),train_ids_sha256=hash_ids(ids[tr]),test_ids_sha256=hash_ids(ids[te])))
    require(ck['oof']['folds']==folds,'Fold OOF non canonici.')
    # Registra e verifica tutti gli artefatti e i report di ciascuna variante Ridge su selection.
    pins=f.pin_external(folder/x for x in ('session.json','ridge.json','scaler.json','split_manifest.json','comparison.csv','comparison_macro.csv'))
    for s,pop in pops.items():
        for name in RIDGE_NAMES:
            _,_,ev=verify_record(folder,name,s,pop,stats,c['identity']['code_sha256'],pins[str(folder/'ridge.json')],roles['fit'],ridge=True,allow_legacy=False)
            pins.update(ev);pins.update(f.pin_external([folder/f'{name}_{s}_metrics.csv']))
    f.check_external(pins)
    return dict(run_dir=str(folder),limit=limit),pins


def attempt_command(root, recipe, folder, campaign):
    # Costruisce la riga di comando del sottoprocesso per Ridge oppure per una ricetta neurale.
    if recipe['id']=='Ridge':
        return [sys.executable,'-m','src.scripts.run_ridge','--scaler-path',str(root/'scaler.json'),'--run-dir',str(folder),'--limit',str(recipe['limit'])]
    return training_command(sys.executable,recipe,campaign,root/'scaler.json',folder)


def run_attempt(root,recipe,evidence,*,execute=False,retry_reason=None, verifier=None, command_builder=None):
    """Verifica sempre i tentativi riusciti; retry solo per guasto registrato."""
    folder=root/recipe['stage']/recipe['id']; attempts=sorted(folder.glob('attempt_*'));pins={}
    def verify(path):
        if verifier is not None:return verifier(path,recipe,evidence)
        return (verify_ridge_run(path,recipe['limit'],evidence) if recipe['id']=='Ridge' else verify_neural(path,recipe,evidence))
    def command(path):
        return command_builder(path,recipe,evidence) if command_builder is not None else attempt_command(root,recipe,path,evidence.c)

    # 1) Ispeziona la cronologia di tutti i tentativi esistenti in ordine consecutivo.
    for i,a in enumerate(attempts,1):
        require(a.name==f'attempt_{i:03d}' and a.is_dir() and a.resolve()==a,
                'Registro tentativi non consecutivo o tramite link.')
        state_path = a / 'attempt.json'
        log_path = a / 'execution.log'
        # Se manca attempt.json richiede una ricevuta di recovery tecnico registrata.
        if not state_path.exists():
            receipt = interruption_evidence(root, state_path, '.campaign.lock')
            require(receipt, 'Tentativo senza stato: recovery tecnico richiesto.')
            pins.update(receipt)
            if log_path.is_file():
                pins.update(f.pin_external([log_path]))
            continue
        require(state_path.resolve() == state_path, 'Stato tentativo tramite link.')
        status=read_json(state_path);cmd=command(a/'run')
        # Verifica coerenza di ricetta, comando, identità, motivazione di eventuale retry e compatibilità runtime.
        require(status['recipe']==recipe and status['command']==cmd and status['identity']==evidence.c['identity'], 'Tentativo con ricetta/identita diversa.')
        require(status.get('retry_reason') is None if i==1 else bool(status.get('retry_reason','').strip()),'Retry senza motivazione.')
        if 'runtime' in evidence.c:
            require(runtime_compatible(evidence.c['runtime'], status.get('runtime')),
                    'Runtime del tentativo incompatibile con la campagna.')
        pins.update(f.pin_external([state_path]))
        if log_path.exists():
            pins.update(f.pin_external([log_path]))
        # Se il tentativo è marcato 'verified', deve essere l'ultimo e superare integralmente la riverifica degli artefatti.
        if status['status']=='verified':
            require(log_path.is_file(), 'Log del tentativo verificato mancante.')
            require(i==len(attempts),'Tentativo successivo a uno gia verificato.')
            result,ev=verify(a/'run');require(status['result']==result and status['artifacts']==ev,'Artefatti del run modificati.')
            pins.update(ev);return result,pins
        # Un tentativo rimasto 'running' è tollerato solo se coperto da ricevuta di recovery; altrimenti deve essere 'failed'.
        if status['status'] == 'running':
            receipt = interruption_evidence(root, state_path, '.campaign.lock')
            require(receipt, 'Tentativo running: recovery tecnico richiesto.')
            pins.update(receipt)
        else:
            require(status['status'] == 'failed', 'Stato del tentativo non riconosciuto.')

    # 2) Nessun tentativo verificato trovato: esegue un nuovo tentativo solo se execute=True (e con retry_reason se è un retry).
    require(execute,'Run mancante o fallito; nessuna verifica positiva.')
    require(not attempts or bool(retry_reason and retry_reason.strip()),'Retry tecnico richiede --retry-reason.')
    attempt_runtime = None
    if 'runtime' in evidence.c:
        attempt_runtime = runtime_identity(evidence.c['device'])
        require(runtime_compatible(evidence.c['runtime'], attempt_runtime),
                'Runtime modificato prima del tentativo.')
    a=folder/f'attempt_{len(attempts)+1:03d}';a.mkdir(parents=True,exist_ok=False)
    cmd=command(a/'run')
    status=dict(schema='greenearthnet.campaign_attempt.v1',status='running',recipe=recipe,command=cmd,
                identity=evidence.c['identity'],retry_reason=retry_reason if attempts else None)
    if attempt_runtime is not None:
        status['runtime'] = attempt_runtime
    # Salva subito lo stato 'running', lancia il sottoprocesso catturando il log e verifica il risultato a fine corsa.
    write_json(a/'attempt.json',status);t0=time.perf_counter()
    print('RUN',recipe['stage'],recipe['id'],'log:',a/'execution.log',flush=True)
    try:
        with (a/'execution.log').open('x',encoding='utf-8') as log:
            run_child(cmd, PROJECT_ROOT, stdout=log, stderr=subprocess.STDOUT)
        result,ev=verify(a/'run')
        require(f.protocol_identity(clean=not evidence.c['debug'])==evidence.c['identity'],'Protocollo modificato durante il run.')
        status.update(status='verified',result=result,artifacts=ev)
    except BaseException as exc:
        status.update(status='failed',error=f'{type(exc).__name__}: {exc}');raise
    finally:
        status['elapsed_sec']=time.perf_counter()-t0;write_json(a/'attempt.json',status)
    pins.update(ev);pins.update(f.pin_external([a/'attempt.json',a/'execution.log']))
    print('OK',recipe['id'],flush=True)
    return result,pins


def stage_records(root,stage,previous,evidence,p,*,execute=False,retry_reason=None):
    # Esegue o verifica tutte le ricette di uno stage e sigilla stage.json.
    pins = {}
    # Da M1 in poi verifica la presenza e l'integrità della ratifica WIS del gruppo.
    if stage != 'M0':
        path, digest = check_wis_ratification(root)
        pins[str(path)] = digest
    recipes=stage_recipes(p,stage,previous,smoke=evidence.c['debug']);records=[]
    # Ridge: una volta su fit completo prima di M1; nello smoke, pilot ridotto.
    ridge=None
    if stage=='M1' or (stage=='M0' and evidence.c['debug']):
        ridge,ev=run_attempt(root,dict(id='Ridge',stage=stage,limit=128 if evidence.c['debug'] else 0),evidence,execute=execute,retry_reason=retry_reason);pins.update(ev)
    for r in recipes:
        result,ev=run_attempt(root,r,evidence,execute=execute,retry_reason=retry_reason);records.append(result);pins.update(ev)
    # Esclude run extra rispetto alle ricette previste, incluso training non registrato.
    folder=root/stage
    require({x.name for x in folder.iterdir() if x.is_dir()}=={r['id'] for r in recipes}|({'Ridge'} if ridge else set()),'Run extra nello stage.')
    f.check_external(pins)
    state=dict(stage=stage,status='verified',debug=evidence.c['debug'] or stage=='M0',records=records,ridge=ridge,inputs=pins)
    path=folder/STAGE_FILE
    # Se stage.json esiste già deve coincidere integralmente con lo stato ricalcolato; altrimenti lo scrive in modalità execute.
    if path.exists():require(read_json(path)==state,'Registro stage non riproducibile.')
    else:
        require(execute,'Registro stage mancante.');write_json(path,state)
    return state


def walk(root,c,p,evidence,*,execute_stage=None,retry_reason=None):
    # Percorre gli stage M0..M4 in ordine stretto, verificando quelli già completati ed eseguendo al massimo `execute_stage`.
    if execute_stage in STAGES[1:]:
        ensure_wis_ratification(root)
    elif (root / 'M1' / STAGE_FILE).is_file():
        check_wis_ratification(root)
    previous={};states=[]
    for stage in STAGES:
        done=(root/stage/STAGE_FILE).is_file()
        if not done and stage!=execute_stage:break
        state=stage_records(root,stage,previous,evidence,p,execute=stage==execute_stage,retry_reason=retry_reason)
        previous[stage]=state['records'];states.append(state)
        if stage==execute_stage:break
    require(execute_stage is None or execute_stage in previous,'Completare gli stage precedenti in ordine.')
    return previous,states


def selection_tables(root,previous,states,stats,pops,finalists):
    """Tutti i run scientifici conservati, anche negativi. Bootstrap su finaliste seed42, ensemble e baseline."""
    # Raccoglie tutti i run scientifici M1–M4 e ne ricalcola punteggi, metriche globali/stratificate e statistiche per area.
    runs=[r for stage in STAGES[1:] for r in previous[stage]]
    score_rows=[];metrics=[];area_rows=[];boots=[];final_stats={};finalist_preds={}
    for r in runs:
        spec=r['recipe'];name=spec['model'];folder=Path(r['run_dir']);label=spec['stage']+'_'+spec['id']
        score_rows.append(dict(stage=spec['stage'],run_id=spec['id'],model=name,ablation=spec['ablation'],seed=spec['seed'],lr=spec['lr'],hidden=spec['hidden'],
                               **{k:r[k] for k in ('epochs','steps','train_seconds','validation_seconds','best_epoch','n_parameters','n_trainable_parameters','wis_val','mae_val')}))
        for s,pop in pops.items():
            with np.load(folder/f'{name}_{s}_predictions.npz',allow_pickle=False) as z:pred=z['y_pred'].copy()
            rows,areas=summarize(pop['y'],pred,pop['valid'],pop['last'],pop['area'],pop['climate'],pop['days'],'probabilistic')
            common=dict(stage=spec['stage'],run_id=spec['id'],model=name,split=s,seed=spec['seed'],kind='probabilistic',debug=False)
            metrics.extend(dict(common,**x) for x in rows);area_rows.extend(dict(common,**x) for x in areas)
            # Memorizza predizioni e statistiche per area dei due finalisti (seed 42) per costruire l'ensemble e i bootstrap.
            if str(folder)==finalists.get(name,{}).get('42'):
                final_stats[(s,name)]=areas
                finalist_preds[(s,name)]=pred
    # Costruisce l'ensemble mediando le predizioni raw dei due finalisti seed 42 e ne calcola le metriche su selection.
    members=sorted(finalists)
    require(len(members)==2 and all((s,m) in finalist_preds for s in pops for m in members),
            'Predizioni seed42 dei due finalisti mancanti per l\'ensemble.')
    for s,pop in pops.items():
        ens_pred=combine_raw_predictions([finalist_preds[(s,m)] for m in members])
        rows,areas=summarize(pop['y'],ens_pred,pop['valid'],pop['last'],pop['area'],pop['climate'],pop['days'],'probabilistic')
        common=dict(stage='ensemble',run_id='ensemble',model='ensemble',split=s,seed=42,kind='probabilistic',debug=False)
        metrics.extend(dict(common,**x) for x in rows);area_rows.extend(dict(common,**x) for x in areas)
        final_stats[(s,'ensemble')]=areas
    # Valuta tutte le baseline (Ridge dalla cartella M1/Ridge, persistenza dal primo finalista M3) sulla stessa selection.
    ridge=Path(states[1]['ridge']['run_dir']);first=members[0];neural=Path(finalists[first]['42'])
    for name in f.BASELINES:
        folder=ridge if name in RIDGE_NAMES else neural;kind='point_only' if name in f.POINT_ONLY else 'probabilistic'
        for s,pop in pops.items():
            with np.load(folder/f'{name}_{s}_predictions.npz',allow_pickle=False) as z:pred=z['y_pred'].copy()
            rows,areas=summarize(pop['y'],pred,pop['valid'],pop['last'],pop['area'],pop['climate'],pop['days'],kind)
            common=dict(stage='baseline',run_id=name,model=name,split=s,seed=42,kind=kind,debug=False)
            metrics.extend(dict(common,**x) for x in rows);area_rows.extend(dict(common,**x) for x in areas);final_stats[(s,name)]=areas
    # B1 identica su ogni M3, indipendentemente da modello/seed. Confronta quantili e report.
    ref=read_json(neural/'persistence_prob.json')
    for r in previous['M3']:
        folder=Path(r['run_dir']);require(read_json(folder/'persistence_prob.json')==ref,'Banca persistenza diversa tra M3.')
        for s in INTERNAL:
            for name in f.BASELINES[:2]:
                with np.load(folder/f'{name}_{s}_predictions.npz',allow_pickle=False) as a,np.load(neural/f'{name}_{s}_predictions.npz',allow_pickle=False) as b:
                    require(np.array_equal(a['y_pred'],b['y_pred']),'Baseline duplicate non identiche.')
    # Esegue il cluster bootstrap appaiato per area contro persistence (MAE), persistence_prob (WIS) e ridge_history_oof (WIS).
    for s in INTERNAL:
        for name in (*members,'ensemble',*f.BASELINES):
            for reference,metric in (('persistence','mae'),('persistence_prob','wis'),('ridge_history_oof','wis')):
                if name==reference or (metric=='wis' and name in f.POINT_ONLY):continue
                result=paired_area_bootstrap(final_stats[(s,reference)],final_stats[(s,name)],metric)
                boots.append(dict(split=s,reference=reference,model=name,debug=False,**result))
    # Compila la tabella compatta di confronto finale interno per finalisti, ensemble e baseline.
    comparisons=[]
    for name in (*members,'ensemble',*f.BASELINES):
        if name in finalists:
            winner=next(r for r in previous['M3'] if r['run_dir']==finalists[name]['42'])['recipe']['id']
            rows=[r for r in metrics if r['stage']=='M3' and r['run_id']==winner and r['level']=='overall']
        elif name=='ensemble':
            rows=[r for r in metrics if r['stage']=='ensemble' and r['model']=='ensemble' and r['level']=='overall']
        else:
            rows=[r for r in metrics if r['model']==name and r['level']=='overall' and r['stage']=='baseline']
        require(len(rows)==len(INTERNAL) and {r['split'] for r in rows}==set(INTERNAL),'Confronto finale interno incompleto.')
        v=rows[0]
        comparisons.append(dict(model=name,kind=v['kind'],mae_val=v['mae'],wis_val=v['wis']))
    return score_rows,metrics,area_rows,boots,comparisons


def complete(root,c,p,evidence,previous,states,*,write=False):
    # Verifica il budget scientifico complessivo, esporta/verifica i 6 CSV e campaign_summary.json.
    require(not c['debug'] and list(previous)==list(STAGES),'Solo M0-M4 completi non-debug consentono summary.')
    wis_path, wis_digest = check_wis_ratification(root)
    require(all(state['inputs'].get(str(wis_path)) == wis_digest for state in states[1:]),
            'Ratifica WIS diversa dalle evidenze M1–M4.')
    finals,statistics,recommended=finalist_statistics(p,previous)
    runs=[r for s in STAGES[1:] for r in previous[s]]
    epochs=sum(r['epochs'] for r in runs);steps=sum(r['steps'] for r in runs)
    require(len(runs)==p['budget']['general_runs_max']==20 and epochs<=p['budget']['general_epochs_max'] and steps<=p['budget']['general_steps_max'][str(c['batch'])],'Cap scientifico superato.')
    stats,pops,_,_=evidence.populations(0)
    data=selection_tables(root,previous,states,stats,pops,finals)
    # Aggiunge `metric_schema` a tutte le righe e verifica (o scrive atomicamente) ciascuno dei 6 CSV della campagna.
    tables=dict(zip(METRIC_FILES,(data[0],statistics,*data[1:])))
    tables={name:[dict(row,metric_schema=METRIC_SCHEMA) for row in rows] for name,rows in tables.items()}
    for name,rows in tables.items():
        path=root/name;payload=pd.DataFrame(rows).to_csv(index=False).encode('utf-8')
        if path.exists():require(path.read_bytes()==payload,f'Tabella alterata: {name}')
        else:
            require(write,'Tabella campagna mancante.');write_bytes_atomic(path, payload)
    # Raccoglie gli hash di tutti gli artefatti di campagna e di stage per sigillare campaign_summary.json.
    pins=f.pin_external([root/'campaign.json',root/'scaler.json',*(root/name for name in METRIC_FILES),*(root/s/STAGE_FILE for s in STAGES)])
    for state in states:pins.update(state['inputs'])
    f.check_external(pins)
    summary=dict(schema=SUMMARY_SCHEMA,metric_schema=METRIC_SCHEMA,status='completed_internal',scope='internal_only',debug=False,identity=c['identity'],manifest_sha256=MANIFEST_SHA256,
                 completed_stages=list(STAGES),scientific_runs=len(runs),scientific_epochs=epochs,scientific_steps=steps,device=c['device'],batch=c['batch'],val_batch=c['val_batch'],
                 scaler_path=str(root/'scaler.json'),ridge_run=states[1]['ridge']['run_dir'],finalists=finals,finalist_statistics=statistics,
                 recommended_neural_family=recommended,decision_m2=[r['recipe']['id'] for r in promote_m2(p,previous)],
                 decision_m3=[r['recipe']['id'] for r in winners_m3(previous)],inputs=pins)
    path=root/SUMMARY
    if path.exists():require(read_json(path)==summary,'Summary non riproducibile.')
    else:
        require(write,'Summary campagna mancante.');write_json(path,summary)
    return summary


def verify_completed_campaign(summary_path):
    """Interfaccia richiesta da P.5.6; nessuna fiducia nel summary senza replay."""
    # Riverifica integralmente l'intera campagna M0–M4 a partire dal percorso di campaign_summary.json.
    path=f.external_file(summary_path);root=root_path(path.parent)
    require(path.name==SUMMARY and not (root/'.campaign.lock').exists(),'Summary non canonico o campagna in esecuzione.')
    c,p=open_campaign(root);require(not c['debug'],'Debug non autorizza freeze.')
    evidence=Evidence(root,c);previous,states=walk(root,c,p,evidence)
    return complete(root,c,p,evidence,previous,states)


def register_wis_ratification(root, source):
    """Conserva i byte della ratifica prima di qualunque tentativo M1."""
    # Copia in modo verificato il file di ratifica WIS dentro la cartella campagna sotto lock esclusivo.
    with exclusive(root):
        require(not (root / 'M1').exists(), 'M1 già iniziato. La ratifica WIS deve precedere M1.')
        path, digest = check_wis_ratification(root, source)
        f.copy_verified(path, root / WIS_RATIFICATION, digest)


def approval_template(root,path):
    # Genera soltanto una bozza non approvata, su summary v2 riprodotto.
    root=Path(root).resolve()
    summary_path=root/SUMMARY
    s=verify_completed_campaign(summary_path)
    require(s.get('schema')==SUMMARY_SCHEMA==f.CAMPAIGN_SCHEMA
            and s.get('metric_schema')==METRIC_SCHEMA==f.METRIC_SCHEMA,
            'Final Protocol: summary non conforme alle metriche E.3.2.')
    dest=output_path(path,DATA_DIR);dest.parent.mkdir(parents=True,exist_ok=True)
    record=dict(schema=f.APPROVAL_SCHEMA,metric_schema=METRIC_SCHEMA,
                decision='pending_group_review',approved_by=[],approved_on='',selection_reason='',
                conventions=f.CONVENTIONS,conventions_confirmed=False,wis_support_ratified=True,
                campaign_summary=str(summary_path),campaign_summary_sha256=sha256(summary_path),
                designated_endpoint='',
                allowed_endpoints=[m+'_calibrated' for m in sorted(s['finalists'])]+['ensemble_calibrated','ridge_history_calibrated'])
    # Non sovrascrivere nemmeno una bozza esistente.
    import json
    with dest.open('x',encoding='utf-8') as out:
        json.dump(record,out,indent=2,allow_nan=False);out.write('\n')
    print('Template NON approvato:',dest)


def execute(a):
    # Dispatcher CLI principale della campagna (plan, init, status, approval-template, wis-template, register-wis, complete-summary, verify, stage).
    if a.mode=='plan':
        p=plan();print('Piano verificato:',PLAN_SHA256)
        for s in p['stages']:print(s['id'],s.get('max_runs',len(s.get('model_ids',[]))),s['epochs'],'epoche max/ricetta')
        print('M1-M4:',p['budget']['general_runs_max'],'run,',p['budget']['general_epochs_max'],'epoche max; M5 opzionale.')
        return
    if a.mode=='init':init(a.run_dir,a.scaler_path,a.device,a.batch,smoke=a.smoke);return
    root=root_path(a.run_dir);c,p=open_campaign(root)
    if a.mode=='status':
        for s in STAGES:print(s,'registro presente (non riverificato)' if (root/s/STAGE_FILE).exists() else 'non completato')
        return
    if a.mode=='approval-template':approval_template(root,a.out);return
    if a.mode in ('wis-template', 'register-wis'):
        require(not c['debug'], 'La ratifica WIS è riservata alla campagna scientifica.')
        if a.mode == 'register-wis':
            register_wis_ratification(root, a.ratification)
        else:
            import json
            dest = output_path(a.out, DATA_DIR)
            require(not paths_overlap(dest, root),
                    'Salvare la bozza WIS fuori dalla campagna.')
            dest.parent.mkdir(parents=True, exist_ok=True)
            with dest.open('x', encoding='utf-8') as stream:
                json.dump(wis_template(root), stream, indent=2, allow_nan=False)
                stream.write('\n')
        return
    evidence=Evidence(root,c)
    if a.mode=='complete-summary':
        # Rigenera i 6 CSV e campaign_summary.json dopo M4 senza lanciare nuovi addestramenti.
        require(not c['debug'], 'Summary scientifico non ammesso nello smoke.')
        with exclusive(root):
            previous,states=walk(root,c,p,evidence)
            complete(root,c,p,evidence,previous,states,write=True)
        print('Summary completato senza nuovi addestramenti.')
        return
    if a.mode=='verify':
        # Riverifica gli stage completati senza scrivere nuovi artefatti.
        require(not (root/'.campaign.lock').exists(),'Campagna in esecuzione.')
        evidence.replay_neural = a.replay_neural
        previous,states=walk(root,c,p,evidence)
        if c['debug']:
            require(list(previous)==['M0'] and states[0]['ridge'] is not None and not (root/SUMMARY).exists(),'Smoke incompleto o summary improprio.')
            print('VALIDAZIONE P.5.7: smoke, 5 modelli + Ridge, budget e report appaiati. Freeze non autorizzato.')
        elif list(previous)==list(STAGES):
            s=complete(root,c,p,evidence,previous,states);print('Campagna scientifica verificata:',s['scientific_runs'],s['scientific_epochs'],s['scientific_steps'])
        else:print('Stage verificati:',list(previous),'; campagna non completa.')
        return
    # Modalità esecuzione stage: M1–M4 richiedono il flag esplicito --execute-scientific e una campagna non-smoke.
    require(a.stage=='M0' or (a.execute_scientific and not c['debug']),'M1-M4 richiedono --execute-scientific dopo revisione del gruppo; smoke vietato.')
    with exclusive(root):
        previous,states=walk(root,c,p,evidence,execute_stage=a.stage,retry_reason=a.retry_reason)
        if a.stage=='M4':
            # Al completamento di M4 genera automaticamente le tabelle finali e campaign_summary.json.
            complete(root,c,p,evidence,previous,states,write=True)
            print('Summary M0-M4 pronto; nessuna approvazione, calibration o evaluation ufficiale.')
        else:
            if a.stage=='M0':
                # Al termine del pilot M0 stampa il profilo di velocità e durata per ciascuna architettura.
                for r in previous['M0']:
                    print(r['recipe']['id'], 'train windows/sec:', r.get('train_windows_per_sec'),
                          'epoch seconds:', r['train_seconds'], 'peak memory:', r.get('memory_peak_bytes'))
            print(a.stage,'verificato; nessuna esecuzione automatica dello stage successivo.')