"""Workflow applicativo per freeze, calibrazione e valutazione finale."""

from __future__ import annotations
from pathlib import Path
from tempfile import mkdtemp
import time
import numpy as np
import pandas as pd
import torch
from src.protocol import final_protocol as f
from src.protocol.campaign_gates import ORDER_LOCK, completed_m5_evidence, mark_selection_started
from src.protocol.session_recovery import exclusive, interruption_evidence
from src.core.artifacts import read_json, sha256, write_json, write_bytes_atomic
from src.core.paths import output_path, paths_overlap
from src.core.runtime import select_device
from src.core.validation import require
from src.protocol.experiment_manifest import MANIFEST_PATH, MANIFEST_SHA256, load_manifest, verify_metadata_snapshot
from src.config import DATA_DIR, TARGET_NAMES, QUANTILES, CLIMATE_TO_IDX
from src.evaluation.advanced_metrics import summarize, paired_area_bootstrap
from src.evaluation.ridge import H, window_features, predict_quantiles, predict_point

def start_dir(path, protected=()):
    # Valida e crea una nuova directory di output impedendo sovrapposizioni con DATA o con i percorsi protetti.
    out=output_path(path,DATA_DIR)
    for p in protected:
        p=Path(p).resolve()
        require(not paths_overlap(out, p), 'Output sovrapposto a una sorgente congelata.')
    out.mkdir(parents=True,exist_ok=False)
    return out


def population(dataset, allowed):
    # Estrae tutti gli array ground-truth, le ancore di persistenza e i metadati della popolazione di valutazione.
    from src.preprocessing.contracts import dataset_indices, dataset_provenance
    from src.evaluation import official
    from src.config import FEATURE_NAMES
    root,idx=dataset_indices(dataset)
    require(root.split in allowed, 'Split non autorizzato nel contesto corrente.')
    ys, masks, last, days, areas, climates, names = [], [], [], [], [], [], []
    for i in idx:
        w=root._windows[i]; require(w.has_target,'Evaluation senza etichette.')
        mask=~w.target_mask; masks.append(mask); ys.append(np.where(mask,w.target,0).astype(np.float32))
        # Ancora della persistenza: last_observation() dello script ufficiale dei docenti.
        last.append(official.last_observation([w.history],[w.history_mask],FEATURE_NAMES)[0])
        # Calcola il lead time in giorni rispetto all'ultimo giorno storico e verifica la coerenza con `positions`.
        lead=(w.target_dates-w.history_dates[-1]).astype('timedelta64[D]').astype(np.int64)
        require(np.array_equal(lead,w.positions+1),'Timeline target non coerente.')
        days.append(lead);areas.append(str(root.area[i]));climates.append(str(root.climate[i]));names.append(root.sample_ids[i])
    return dict(ids=np.asarray(names),y=np.asarray(ys),valid=np.asarray(masks),last=np.asarray(last,dtype=np.float32),
                days=np.asarray(days),area=np.asarray(areas),climate=np.asarray(climates),
                climate_idx=np.asarray([CLIMATE_TO_IDX.get(c,0) for c in climates]),provenance=dataset_provenance(dataset))


def ridge_inputs(dataset):
    """Nessuna etichetta entra nel forward Ridge, anche nel custom hidden."""
    # Estrae per ogni finestra del dataset le feature tabellari e l'ancora di persistenza per i modelli Ridge.
    from src.preprocessing.contracts import dataset_indices
    root,idx=dataset_indices(dataset)
    xs,last=[],[]
    for i in idx:
        w=root._windows[i]
        a,b=window_features(w.history,w.future,w.history_mask,w.future_mask,w.positions)
        xs.append(a);last.append(b)
    return np.asarray(xs),np.asarray(last)


def freeze(approval, out):
    """Verifica gli artefatti e serializza il freeze rispetto a M5."""
    # Acquisisce il lock di ordinamento sulla campagna per garantire che un eventuale M5 sia completo prima del freeze.
    from src.protocol.campaign import root_path

    current = f.protocol_identity()
    group, campaign, summary_path = f.read_approval(approval, current)
    with exclusive(root_path(summary_path.parent), lock_name=ORDER_LOCK):
        m5_pins = completed_m5_evidence(summary_path)
        return _freeze_selection(approval, out, current, group, campaign, summary_path, m5_pins)


def _freeze_selection(approval, out, current, a, c, cpath, m5_pins):
    # Esegue la riverifica integrale della campagna, dei finalisti, di Ridge e di B1, quindi copia e sigilla il freeze di selezione.
    from src.evaluation.ridge_runner import runner_sha256
    from src.protocol.inputs import prepare_scaler
    from src.evaluation.advanced_sessions import load_populations, verify_record
    from src.evaluation.ridge_verification import verify as verify_ridge
    from src.evaluation.baselines import ProbabilisticPersistenceBaseline
    approval=f.external_file(approval)
    manifest=load_manifest();verify_metadata_snapshot(manifest)
    # P.5.7 produce un summary solo dopo la verifica della campagna intera.
    # Il suo verificatore deve confermare il risultato prima di autorizzare il freeze.
    try:
        from src.protocol.campaign import verify_completed_campaign
    except ImportError as exc:
        raise ValueError('P.5.7: verificatore della campagna non ancora disponibile; freeze bloccato.') from exc
    require(verify_completed_campaign(cpath)==c,'Verificatore campagna non conferma il summary.')
    # Carica scaler e popolazioni interne su selection e raccoglie gli hash sorgente iniziali (approvazione, summary, scaler, piano, manifest, M5).
    scaler_path=f.external_file(c['scaler_path'])
    scaler,_=prepare_scaler(scaler_path); stats,pops=load_populations(scaler_path,0)
    require(stats==scaler.to_dict(),'Scaler non appaiato.')
    pins=f.pin_external([approval,cpath,scaler_path,f.PLAN,MANIFEST_PATH]);pins.update(c['inputs'])
    pins.update(m5_pins)
    copies={'approval.json':approval,'campaign_summary.json':cpath,'scaler.json':scaler_path,
            'split_manifest.json':MANIFEST_PATH,'experiment_plan.json':f.PLAN}
    # Verifica tutti e 3 i seed (42, 43, 44) dei due finalisti neurali, controlla l'identità della ricetta e seleziona il seed 42 da congelare.
    finalists={}
    for model,runs in sorted(c['finalists'].items()):
        recipe=None; finalists[model]={}
        for seed in f.SEEDS:
            folder=Path(runs[seed]).resolve()
            ck,r,ev=f.verify_finalist_run(folder,manifest,current,stats,pops,model,seed,c['batch'],c['device'])
            require(recipe is None or recipe==r,'Repliche con iperparametri differenti.')
            recipe=r;pins.update(ev)
            finalists[model][seed]=dict(checkpoint_sha256=ev[str(folder/'best.pt')],recipe=r,run=str(folder))
            if seed=='42': copies[model+'.pt']=folder/'best.pt'
    # Verifica il run Ridge definitivo e i relativi report su selection, aggiungendo `ridge.json` alle copie da congelare.
    ridge=Path(c['ridge_run']).resolve();rs,rc,_=verify_ridge(ridge)
    require(rs['scope']=='internal_only' and rs['debug'] is False and rc['debug'] is False and rc['limit']==0 and
            rc['fit']==f.expected_provenance(manifest,'fit') and rc['scaler']==stats and
            rc['code_sha256']==current['code_sha256'] and rc['runner_sha256']==runner_sha256(),
            'Ridge non conforme al fit definitivo.')
    ridge_path=ridge/'ridge.json'; pins.update(f.pin_external(ridge/p for p in ('ridge.json','session.json','scaler.json','split_manifest.json','comparison.csv','comparison_macro.csv')))
    for split,pop in pops.items():
        for name in ('ridge_history_point','ridge_history_oof','ridge_weather_future_point'):
            _,_,ev=verify_record(ridge,name,split,pop,stats,current['code_sha256'],sha256(ridge_path),rc['fit'],ridge=True,allow_legacy=False);pins.update(ev)
    copies['ridge.json']=ridge_path
    # B1 e' stimata sul fit del primo seed42 finalista; deve essere gia' esportata.
    first=sorted(finalists)[0]; pp=Path(c['finalists'][first]['42']).resolve()/'persistence_prob.json'
    pm=ProbabilisticPersistenceBaseline.load(pp)
    require(pm.fit_provenance==rc['fit'] and pm.n_fit_samples==rc['fit']['n_windows'] and pm.is_fitted,
            'Persistenza probabilistica diversa dal fit.')
    require(np.array_equal(pm.fallback_values.detach().cpu().numpy(),np.asarray(stats['target_mean'],dtype=np.float32)), 'Fallback baseline non conforme.')
    pins.update(f.pin_external([pp]));copies['persistence_prob.json']=pp
    # Ricontrolla tutte le sorgenti, impedisce sovrapposizioni con directory protette e registra l'inizio del freeze.
    f.check_external(pins)
    protected = [Path(p).parent for p in pins if Path(p).parent != f.PROJECT_ROOT
                 and not Path(p).is_relative_to(f.PROJECT_ROOT/'configs')]
    target = output_path(out, DATA_DIR)
    require(not any(paths_overlap(target, p) for p in protected),
            'Output sovrapposto a una sorgente congelata.')
    require(not target.exists(), 'La directory per il freeze deve essere nuova.')
    marker = mark_selection_started(cpath, target, pins[str(approval)])
    pins.update(f.pin_external([marker]))
    # Copia in modo verificato tutti gli artefatti in una directory di staging temporanea e la pubblica atomicamente.
    target.parent.mkdir(parents=True, exist_ok=True)
    out = Path(mkdtemp(prefix=f".{target.name}-", dir=target.parent))
    for name,p in copies.items():f.copy_verified(p,out/name,pins[str(Path(p).resolve())])
    f.check_external(pins)
    s=dict(schema=f.SELECTION_SCHEMA,scope='internal_only',debug=False,identity=current,
           manifest_sha256=MANIFEST_SHA256,finalists=finalists,device=c['device'],batch=c['batch'],val_batch=c['val_batch'],
           designated_endpoint=a['designated_endpoint'],endpoints=f.expected_endpoints(list(finalists)),
           approval_path=str(approval),source_evidence=pins,artifacts=f.pin_local(out,copies),**f.frozen_metric_identity())
    path, digest = publish_selection(out, target, s)
    print('FREEZE SELEZIONE:', path, digest, flush=True)
    return path, digest


def publish_selection(staging, target, selection):
    """Espone la directory definitiva solo dopo manifest e digest."""
    # Scrive `selection.json` e `selection.sha256` nella directory di staging, poi la rinomina atomicamente in `target`.
    staging, target = Path(staging), Path(target)
    write_json(staging / 'selection.json', selection)
    digest = sha256(staging / 'selection.json')
    write_bytes_atomic(staging / 'selection.sha256', (digest + chr(10)).encode())
    require(not target.exists(), 'Destinazione freeze gia presente.')
    staging.rename(target)
    return target / 'selection.json', digest


def evaluate_neural(model,dataset,scaler,device,batch,pop):
    # Esegue l'inferenza di un modello/baseline PyTorch verificando lo schema del report e l'allineamento esatto con `pop`.
    from src.evaluation.evaluator import evaluate_model
    from src.preprocessing.contracts import make_loader
    r=evaluate_model(model,make_loader(dataset,batch),scaler=scaler,device=device,return_predictions=True)
    from src.evaluation.report_schema import require_current_report
    require_current_report(r)
    b=r['predictions']
    require(np.array_equal(b['sample_ids'],pop['ids']) and np.array_equal(b['y_true'],pop['y'],equal_nan=True)
            and np.array_equal(b['target_valid'],pop['valid']) and np.array_equal(b['last_clear_target_raw'],pop['last'],equal_nan=True)
            and np.array_equal(b['climate_idx'],pop['climate_idx']), 'Predizioni non appaiate alla popolazione.')
    return b['y_pred']


def internal_datasets(scaler, manifest):
    # Carica la validation interna `train_val` senza dropout e la partiziona nelle due metà canoniche `selection` e `calibration`.
    from src.preprocessing.dataset import GreenEarthNetDataset
    from src.protocol.experiment_manifest import split_fixed_validation
    ds=GreenEarthNetDataset('train_val',scaler=scaler,climate_dropout_prob=0,weather_dropout_prob=0)
    sel,cal=split_fixed_validation(ds,manifest)
    return {'selection':sel,'calibration':cal}


def metric_rows(pop,pred,name,role,kind='probabilistic'):
    # Calcola metriche riassuntive e statistiche per area arricchendo ogni riga con i metadati di modello, split e schema.
    rows,areas=summarize(pop['y'],pred,pop['valid'],pop['last'],pop['area'],pop['climate'],pop['days'],kind)
    common=dict(model=name,split=role,kind=kind,debug=False,metric_schema=f.METRIC_SCHEMA)
    return [dict(common,**r) for r in rows],[dict(common,**r) for r in areas]


def calibrate(selection, digest, out, *, retry_reason=None, workers_stopped=False):
    """Dopo il freeze: calibration sulla meta' riservata della validation; nessuna selezione da questi risultati."""
    # Verifica il freeze di selezione, acquisisce il lock esclusivo della calibrazione e delega a `_calibrate`.
    sp,s=f.read_selection(selection,digest)
    with exclusive(sp.parent, lock_name='.calibration.lock'):
        return _calibrate(sp, s, digest, out,
                          retry_reason=retry_reason,
                          workers_stopped=workers_stopped)


def begin_calibration_attempt(sp, digest, out, *,
                              retry_reason=None, workers_stopped=False):
    """Nuovo tentativo con conservazione delle evidenze precedenti.
    Deve essere chiamata sotto il lock esclusivo della calibrazione."""
    # Prepara una nuova directory di calibrazione e aggiorna `calibration_started.json`, gestendo l'archiviazione di eventuali tentativi falliti.
    marker = sp.parent / "calibration_started.json"
    target = output_path(out, DATA_DIR)
    require(not target.exists(), "Directory calibration gia presente.")
    require(not paths_overlap(target, sp.parent),
            "Calibration sovrapposta al freeze.")

    record = dict(selection_sha256=digest, calibration_dir=str(target))
    protected = [sp.parent]

    if marker.exists():
        # Se esiste già un marker, un nuovo tentativo è ammesso solo come retry tecnico esplicito con worker arrestati.
        require(isinstance(retry_reason, str) and retry_reason.strip()
                and workers_stopped is True,
                "Tentativo di calibration gia registrato: "
                "retry tecnico e conferma dei worker richiesti.")

        require(not marker.is_symlink(), "Marker tramite link.")
        old = read_json(marker)
        require(old.get("selection_sha256") == digest,
                "Tentativo precedente associato a una selezione diversa.")

        # Verifica che la directory del tentativo precedente sia valida, separata e non già completata.
        previous = Path(old["calibration_dir"])
        require(previous.is_absolute() and previous.resolve() == previous
                and previous.is_dir()
                and not paths_overlap(previous, sp.parent),
                "Directory del tentativo precedente non valida.")
        require(not paths_overlap(target, previous),
                "Il retry richiede una nuova directory.")

        session = previous / "session.json"
        status = "missing"
        if session.exists():
            require(not session.is_symlink(), "Sessione tramite link.")
            state = read_json(session)
            require(state.get("schema") == f.CALIBRATION_SESSION_SCHEMA
                    and state.get("selection_sha256") == digest,
                    "Sessione precedente incompatibile.")
            f.check_frozen_metric_identity(state)
            status = state.get("status")
            require(status in ("running", "failed"),
                    "Tentativo completato o stato non riconosciuto.")

        require(not (previous / "final.sha256").exists(),
                "Digest finale gia presente: verificare il completamento "
                "prima di autorizzare un nuovo tentativo.")

        # Controlla l'integrità dell'eventuale storico di recovery precedente ed esclude symlink negli artefatti vecchi.
        history = dict(old.get("recovery_inputs", {}))
        if history:
            f.check_external(history)

        paths = list(previous.rglob("*"))
        require(not any(p.is_symlink() for p in paths),
                "Artefatti precedenti tramite link.")

        # Archivia una copia verificata del vecchio marker e salva una ricevuta di retry con tutti gli hash del tentativo fallito.
        journal = sp.parent / "calibration_recovery"
        require(not journal.is_symlink(), "Journal tramite link.")
        journal.mkdir(exist_ok=True)
        archive = Path(mkdtemp(prefix="attempt-", dir=journal))

        archived_marker = archive / marker.name
        f.copy_verified(marker, archived_marker, sha256(marker))

        pins = f.pin_external(
            [archived_marker, *[p for p in paths if p.is_file()]]
        )

        receipt = archive / "receipt.json"
        write_json(receipt, dict(
            schema="greenearthnet.calibration_retry.v1",
            selection_sha256=digest,
            previous_dir=str(previous),
            previous_status=status,
            new_dir=str(target),
            reason=retry_reason.strip(),
            workers_stopped=True,
            inputs=pins,
        ))

        history.update(pins)
        history.update(f.pin_external([receipt]))
        record["recovery_inputs"] = history
        protected.append(previous)

    else:
        # Al primo tentativo vieta di passare parametri di retry.
        require(retry_reason is None and not workers_stopped,
                "Nessun tentativo precedente da recuperare.")

    out = start_dir(target, protected)
    write_json(marker, record)
    return out


def verified_calibrated_prediction(raw, replay, factors, device):
    """Esporta la trasformazione raw e verifica il forward ricaricato."""
    # Ricalcola lo scaling degli intervalli direttamente dalle predizioni raw e verifica la coincidenza con il modello ricaricato.
    from src.modeling.calibration import scale_intervals

    expected = scale_intervals(
        torch.as_tensor(raw, device=device), factors
    ).cpu().numpy()

    require(replay.shape == expected.shape
            and np.allclose(replay, expected, rtol=1e-6, atol=1e-7),
            "Reload del calibratore numericamente incoerente.")

    return expected


def _calibrate(sp, s, digest, out, *,
               retry_reason=None, workers_stopped=False):
    # Esegue l'intera calibrazione post-hoc su `calibration` (finalisti, ensemble, Ridge), esporta le diagnostiche e pubblica il freeze finale.
    from src.preprocessing.scaler import ArcsinhScaler
    from src.modeling.training import load_checkpoint
    # NOTA: `scale_intervals` è importata qui ma non utilizzata direttamente in questa funzione.
    from src.modeling.calibration import CalibratedModel, fit_interval_scale, scale_intervals, SCHEME, NOMINAL
    from src.modeling.ensemble import EnsembleModel, SCHEME as ENSEMBLE_SCHEME, combine_raw_predictions, validate_weights
    manifest=load_manifest();verify_metadata_snapshot(manifest)
    device=select_device(s['device']); scaler=ArcsinhScaler.from_json(sp.parent/'scaler.json')
    require(scaler.source=='fit_only' and scaler.provenance['fit_id_sha256']==manifest['scaler_fit_id_sha256'],'Scaler diverso.')
    out = begin_calibration_attempt(
        sp, digest, out, retry_reason=retry_reason,
        workers_stopped=workers_stopped
    )
    state=dict(schema=f.CALIBRATION_SESSION_SCHEMA,status='running',selection_sha256=digest,
               **f.frozen_metric_identity())
    write_json(out/'session.json',state)
    try:
        # 1) Carica `selection` e `calibration`, verifica la provenienza contro il manifest e prepara il contenitore di export.
        datasets=internal_datasets(scaler,manifest)
        pops={r:population(ds,('train_val',)) for r,ds in datasets.items()}
        for role,p in pops.items():
            exp=f.expected_provenance(manifest,role);exp.pop('areas',None)
            require(p['provenance']==exp,'Popolazione non conforme al freeze.')
        calroles=('calibration',)
        join=lambda key:np.concatenate([pops[r][key] for r in calroles])
        y,valid,last=join('y'),join('valid'),join('last')
        require(len(set(join('ids')))==len(y),'Calibration non disgiunte.')
        rows=[]; exported={}; member_raw={}
        for r,p in pops.items():
            for k in ('ids','y','valid','last','area','climate','days'):exported[r+'__'+k]=p[k]
        # 2) Calibra ciascuno dei due finalisti neurali (seed 42), salva il checkpoint calibrato e verifica il replay dopo reload.
        members=sorted(s['finalists'])
        for model in members:
            parent=sp.parent/(model+'.pt');m,ms,ck=load_checkpoint(parent,device)
            require(ms.to_dict()==scaler.to_dict(),'Scaler checkpoint diverso.')
            f.validate_full_checkpoint(ck,manifest,s['identity'],scaler.to_dict(),model,42,s['batch'],s['device'])
            raw={r:evaluate_neural(m,ds,scaler,device,s['val_batch'],pops[r]) for r,ds in datasets.items()}
            member_raw[model]=raw
            pred=np.concatenate([raw[r] for r in calroles]); factors,counts=fit_interval_scale(dict(y_pred=pred,y_true=y,target_valid=valid))
            record=dict(scheme=SCHEME,scale='raw',nominal=NOMINAL,target_names=list(TARGET_NAMES),quantiles=list(QUANTILES),
                        factors=factors,n_valid=counts,fit=ck['provenance']['calibration_reserved'],
                        parent_sha256=sha256(parent),selection_freeze_sha256=digest,
                        assessment_note='Calibration in-sample; selection diagnostica gia usata. Nessun nuovo ranking.')
            derived=dict(ck,calibration=record);target=out/(model+'_calibrated.pt')
            f.validate_calibration_record(derived,ck,sha256(parent),digest);torch.save(derived,target)
            calibrated,_,_=load_checkpoint(target,device)
            for role,ds in datasets.items():
                p=pops[role]; adj=evaluate_neural(calibrated,ds,scaler,device,s['val_batch'],p)
                adj = verified_calibrated_prediction(
                    raw[role], adj, factors, device
                )
                for name,forecast in ((model,raw[role]),(model+'_calibrated',adj)):
                    exported[role+'__'+name]=forecast; rr,_=metric_rows(p,forecast,name,role);rows.extend(rr)
            del m,calibrated
        # Ensemble convesso dei due finalisti in scala raw + calibrazione post-hoc su calibration.
        ens_weights=list(validate_weights(len(members)))
        member_models=[]
        for model in members:
            m_loaded,ms_loaded,_=load_checkpoint(sp.parent/(model+'.pt'),device)
            require(ms_loaded.to_dict()==scaler.to_dict(),'Scaler checkpoint membro ensemble diverso.')
            member_models.append(m_loaded)
        ensemble_model=EnsembleModel(member_models,scaler,ens_weights).to(device).eval()
        ens_raw={r:evaluate_neural(ensemble_model,ds,scaler,device,s['val_batch'],pops[r]) for r,ds in datasets.items()}
        for role in datasets:
            expected_avg=combine_raw_predictions([member_raw[m][role] for m in members],ens_weights)
            require(np.allclose(ens_raw[role],expected_avg,rtol=1e-6,atol=1e-7),
                    'Predizioni ensemble incoerenti con la media dei membri.')
        # Stima i fattori conformali dell'ensemble sulla partizione `calibration`, salva `ensemble_calibration.json` e verifica il reload.
        ens_pred=np.concatenate([ens_raw[r] for r in calroles])
        ens_factors,ens_counts=fit_interval_scale(dict(y_pred=ens_pred,y_true=y,target_valid=valid))
        ens_record=dict(
            scheme=SCHEME, ensemble_scheme=ENSEMBLE_SCHEME, scale='raw', nominal=NOMINAL,
            target_names=list(TARGET_NAMES), quantiles=list(QUANTILES),
            members=members, weights=ens_weights,
            member_sha256={m:sha256(sp.parent/(m+'.pt')) for m in members},
            factors=ens_factors, n_valid=ens_counts,
            fit={'train_val':f.expected_provenance(manifest,'calibration')},
            selection_freeze_sha256=digest,
            assessment_note='Calibration in-sample; selection diagnostica gia usata. Nessun nuovo ranking.',
        )
        f.validate_ensemble_calibration_record(ens_record,s,manifest,digest)
        write_json(out/'ensemble_calibration.json',ens_record)
        ens_loaded=read_json(out/'ensemble_calibration.json')
        f.validate_ensemble_calibration_record(ens_loaded,s,manifest,digest)
        reloaded_members=[load_checkpoint(sp.parent/(m+'.pt'),device)[0] for m in ens_loaded['members']]
        calibrated_ensemble=CalibratedModel(
            EnsembleModel(reloaded_members,scaler,ens_loaded['weights']),scaler,ens_loaded['factors']
        ).to(device).eval()
        for role,ds in datasets.items():
            p=pops[role]; adj=evaluate_neural(calibrated_ensemble,ds,scaler,device,s['val_batch'],p)
            adj = verified_calibrated_prediction(
                ens_raw[role], adj, ens_loaded['factors'], device
            )
            for name,forecast in (('ensemble',ens_raw[role]),('ensemble_calibrated',adj)):
                exported[role+'__'+name]=forecast; rr,_=metric_rows(p,forecast,name,role);rows.extend(rr)
        del member_models,reloaded_members,ensemble_model,calibrated_ensemble
        # 3) Stima la banca dei quantili residui Ridge su `calibration` ed esporta le predizioni delle 3 varianti Ridge.
        ridge=read_json(sp.parent/'ridge.json'); xx={r:ridge_inputs(ds) for r,ds in datasets.items()}
        for r,(x,l) in xx.items():require(np.array_equal(l,pops[r]['last'],equal_nan=True),'Anchor Ridge non appaiata.')
        points={r:predict_point(ridge['history'],x[...,:len(H)],l) for r,(x,l) in xx.items()}
        bank=f.ridge_calibration_bank(dict(y=y,valid=valid,last=last),np.concatenate([points[r] for r in calroles]),
                    fit={'train_val':f.expected_provenance(manifest,'calibration')},
                    parent_digest=sha256(sp.parent/'ridge.json'),selection_digest=digest)
        write_json(out/'ridge_calibration.json',bank)
        for role,(x,l) in xx.items():
            for name,b in (('ridge_history_point',None),('ridge_history_oof',ridge['oof']),('ridge_history_calibrated',bank)):
                pred=predict_quantiles(ridge['history'],x[...,:len(H)],l,b)
                exported[role+'__'+name]=pred;rr,_=metric_rows(pops[role],pred,name,role,'point_only' if b is None else 'probabilistic');rows.extend(rr)
        # 4) Esporta `calibration_metrics.csv` e `calibration_predictions.npz`, verifica il freeze finale e sigilla `final.sha256`.
        pd.DataFrame(rows).to_csv(out/'calibration_metrics.csv',index=False)
        np.savez_compressed(out/'calibration_predictions.npz',**exported)
        # Verifica immutabilita dei parent PRIMA di autorizzare V.
        f.read_selection(sp,digest)
        files=['ridge_calibration.json','ensemble_calibration.json','calibration_metrics.csv','calibration_predictions.npz',
               *[m+'_calibrated.pt' for m in members]]
        final=dict(schema=f.FINAL_SCHEMA,scope='official_frozen',debug=False,identity=s['identity'],manifest_sha256=MANIFEST_SHA256,
                   selection_path=str(sp),selection_sha256=digest,
                   calibration_started_sha256=sha256(sp.parent/'calibration_started.json'),
                   endpoints=s['endpoints'],designated_endpoint=s['designated_endpoint'],
                   splits=list(f.OFFICIAL),device=s['device'],val_batch=s['val_batch'],artifacts=f.pin_local(out,files),
                   **f.frozen_metric_identity())
        write_json(out/'final.json',final); fd=sha256(out/'final.json')
        f.read_final(out/'final.json',fd,require_complete=False)
        write_bytes_atomic(out/'final.sha256', (fd + chr(10)).encode())
        state.update(status='completed',final_sha256=fd)
    except BaseException as exc:
        state.update(status='failed',error=f'{type(exc).__name__}: {exc}');raise
    finally:write_json(out/'session.json',state)
    print('FREEZE FINALE:',out/'final.json',fd,flush=True)
    return out/'final.json',fd


def load_endpoints(fp,final,sp,selection):
    # Ricarica dal doppio freeze scaler, device, tutti i modelli neurali/ensemble/persistenza, Ridge e banca di calibrazione.
    from src.modeling.calibration import CalibratedModel
    from src.modeling.ensemble import EnsembleModel
    from src.modeling.training import load_checkpoint
    from src.preprocessing.scaler import ArcsinhScaler
    from src.evaluation.baselines import DeterministicPersistenceBaseline, ProbabilisticPersistenceBaseline
    scaler=ArcsinhScaler.from_json(sp.parent/'scaler.json');device=select_device(final['device'])
    neural={}
    for m in sorted(selection['finalists']):
        for name,path in ((m,sp.parent/(m+'.pt')),(m+'_calibrated',fp.parent/(m+'_calibrated.pt'))):
            model,sc,ck=load_checkpoint(path,device)
            require(sc.to_dict()==scaler.to_dict(),'Scaler endpoint diverso.')
            neural[name]=model
    ens_cal=read_json(fp.parent/'ensemble_calibration.json')
    members=ens_cal['members']
    require(members==sorted(selection['finalists']),'Membri ensemble diversi dai finalisti.')
    neural['ensemble']=EnsembleModel([neural[m] for m in members],scaler,ens_cal['weights']).to(device).eval()
    neural['ensemble_calibrated']=CalibratedModel(neural['ensemble'],scaler,ens_cal['factors']).to(device).eval()
    neural['persistence']=DeterministicPersistenceBaseline(fallback_values=scaler.target_mean.tolist())
    neural['persistence_prob']=ProbabilisticPersistenceBaseline.load(sp.parent/'persistence_prob.json')
    ridge=read_json(sp.parent/'ridge.json'); bank=read_json(fp.parent/'ridge_calibration.json')
    return scaler,device,neural,ridge,bank


def final_predictions(dataset,pop,scaler,device,neural,ridge,bank,batch,endpoints):
    # Produce le predizioni raw per tutti gli endpoint richiesti (modelli PyTorch/persistenza e le 4 varianti Ridge).
    x,l=ridge_inputs(dataset);require(np.array_equal(l,pop['last'],equal_nan=True),'Anchor non appaiata.')
    recipes={'ridge_history_point':(ridge['history'],x[...,:len(H)],None),
             'ridge_history_oof':(ridge['history'],x[...,:len(H)],ridge['oof']),
             'ridge_history_calibrated':(ridge['history'],x[...,:len(H)],bank),
             'ridge_weather_future_point':(ridge['weather'],x,None)}
    return {name:(evaluate_neural(neural[name],dataset,scaler,device,batch,pop) if name in neural
                  else predict_quantiles(recipes[name][0],recipes[name][1],l,recipes[name][2])) for name in endpoints}


def official_dir(root, digest, retry_reason):
    """Un'unica campagna completa; retry documentato solo dopo fallimento tecnico."""
    # Verifica la sequenza di eventuali tentativi ufficiali precedenti (bloccando retry su sessioni completate) e crea `official_attempt_NNN`.
    root=Path(root); attempts=sorted(root.glob('official_attempt_*'))
    if attempts:
        require(bool(retry_reason and retry_reason.strip()),'Tentativo gia presente: retry tecnico esplicito richiesto.')
        for i,p in enumerate(attempts,1):
            require(p.name==f'official_attempt_{i:03d}' and p.is_dir() and p.resolve()==p,
                    'Registro tentativi non consecutivo o tramite link.')
            state_path = p / 'session.json'
            if not state_path.exists():
                require(interruption_evidence(root, state_path, '.official.lock'), 'Sessione senza stato: recovery richiesto.')
                continue
            require(state_path.resolve() == state_path, 'Stato sessione tramite link.')
            r=read_json(state_path)
            require(r.get('schema')==f.OFFICIAL_SESSION_SCHEMA and r.get('final_sha256')==digest,
                    'Sessione legacy o freeze diverso: retry bloccato.')
            if r.get('status') == 'running':
                require(interruption_evidence(root, state_path, '.official.lock'), 'Sessione running: recovery richiesto.')
            else:
                require(r.get('status') == 'failed', 'Sessione completata o non riconosciuta: retry bloccato.')
            f.check_frozen_metric_identity(r)
    else:require(not retry_reason,'Nessun tentativo precedente da ripetere.')
    out=root/f'official_attempt_{len(attempts)+1:03d}'
    out.mkdir(exist_ok=False)
    return out


def evaluate_official(final_path,digest,*,execute=False,retry_reason=None):
    # Gate di ingresso alla valutazione ufficiale (Fase V): richiede `--execute-official`, doppio freeze valido e lock esclusivo.
    require(execute is True,'Accesso ufficiale richiede --execute-official dopo freeze.')
    fp,final,sp,s=f.read_final(final_path,digest)
    with exclusive(fp.parent, lock_name='.official.lock'):
        return _evaluate_official(fp, final, sp, s, digest, retry_reason)


def _evaluate_official(fp, final, sp, s, digest, retry_reason):
    # Valuta tutti gli endpoint congelati sugli split ufficiali (`val_id`, `ood_s`, `ood_t`), esporta NPZ, CSV e bootstrap appaiato.
    out=official_dir(fp.parent,digest,retry_reason)
    state=dict(schema=f.OFFICIAL_SESSION_SCHEMA,status='running',final_sha256=digest,
               endpoints=final['endpoints'],designated_endpoint=final['designated_endpoint'],retry_reason=retry_reason,
               **f.frozen_metric_identity())
    write_json(out/'session.json',state);t0=time.perf_counter()
    try:
        from src.preprocessing.dataset import GreenEarthNetDataset
        verify_metadata_snapshot(load_manifest())
        scaler,device,models,ridge,bank=load_endpoints(fp,final,sp,s)
        rows,areas,boots=[],[],[];counts={}
        for split in final['splits']:
            # Carica ciascuno split ufficiale verificandone il conteggio esatto atteso prima di eseguire l'inferenza.
            ds=GreenEarthNetDataset(split,scaler=scaler,climate_dropout_prob=0,weather_dropout_prob=0,
                                    allow_official_evaluation=True)
            require(len(ds)==f.OFFICIAL_COUNTS[split],'Snapshot ufficiale con conteggio diverso: interrompere.')
            pop=population(ds,f.OFFICIAL);counts[split]=pop['provenance']
            preds=final_predictions(ds,pop,scaler,device,models,ridge,bank,final['val_batch'],final['endpoints'])
            stats={}
            # Calcola metriche, statistiche per area e salva le predizioni NPZ per ogni endpoint.
            for name,pred in preds.items():
                kind='point_only' if name in f.POINT_ONLY else 'probabilistic'
                rr,aa=metric_rows(pop,pred,name,split,kind);rows.extend(rr);areas.extend(aa);stats[name]=aa
                np.savez_compressed(out/f'{name}_{split}_predictions.npz',sample_ids=pop['ids'],y_true=pop['y'],target_valid=pop['valid'],
                       last_clear_raw=pop['last'],area=pop['area'],climate=pop['climate'],
                       climate_idx=pop['climate_idx'],lead_days=pop['days'],y_pred=pred)
            # Esegue il cluster bootstrap appaiato per area contro le tre baseline di riferimento su ciascuno split.
            for name in final['endpoints']:
                for ref,metric in [('persistence','mae'),('persistence_prob','wis'),('ridge_history_oof','wis')]:
                    if name==ref or (metric=='wis' and name in f.POINT_ONLY):continue
                    b=paired_area_bootstrap(stats[ref],stats[name],metric)
                    boots.append(dict(split=split,reference=ref,model=name,metric_schema=f.METRIC_SCHEMA,**b))
            del ds,pop,preds
        # Salva le 4 tabelle CSV ufficiali, ricontrolla il freeze finale e registra tutti gli hash in `session.json`.
        table=pd.DataFrame(rows);table.to_csv(out/'metrics.csv',index=False)
        table[table.level=='overall'].to_csv(out/'comparison.csv',index=False)
        pd.DataFrame(areas).to_csv(out/'area_stats.csv',index=False)
        pd.DataFrame(boots).to_csv(out/'paired_area_bootstrap.csv',index=False)
        f.read_final(fp,digest)
        state.update(status='completed',data=counts,elapsed_sec=time.perf_counter()-t0,
                     artifacts=f.pin_local(out,[p.name for p in out.iterdir() if p.name!='session.json']))
    except BaseException as exc:
        state.update(status='failed',error=f'{type(exc).__name__}: {exc}');raise
    finally:write_json(out/'session.json',state)
    print('V completata: endpoint e split congelati; nessun fit o ranking retroattivo.',flush=True)
    return out


def predict_hidden(final_path,digest,data_dir,out,*,execute=False,trusted_npz=False):
    # Esegue inferenza label-free su una cartella custom esterna usando esclusivamente `designated_endpoint` dal freeze finale.
    require(execute is True,'Predict hidden richiede consenso esplicito dopo freeze.')
    fp,final,sp,s=f.read_final(final_path,digest)
    root=Path(data_dir).expanduser().resolve(); official=Path(DATA_DIR).resolve()
    require(root.exists() and not paths_overlap(root, official), 'Hidden custom sovrapposto a DATA.')
    dest=output_path(out,DATA_DIR,root)
    require(not any(paths_overlap(dest, p.parent) for p in (fp,sp)),
            'Output hidden sovrapposto a un freeze.')
    from src.preprocessing.dataset import GreenEarthNetDataset
    from src.preprocessing.contracts import dataset_indices,make_loader
    from src.evaluation.evaluator import evaluate_model
    scaler,device,models,ridge,bank=load_endpoints(fp,final,sp,s)
    ds=GreenEarthNetDataset('custom',data_dir=root,scaler=scaler,climate_dropout_prob=0,weather_dropout_prob=0,
                            trusted_custom_npz=trusted_npz)
    base,idx=dataset_indices(ds);name=final['designated_endpoint'];ids=np.asarray([base.sample_ids[i] for i in idx])
    # Non accedere a y_true/target_valid ne' calcolare metriche.
    if name in models:
        b=evaluate_model(models[name],make_loader(ds,final['val_batch']),scaler=scaler,device=device,inference_only=True)['predictions']
        require(np.array_equal(ids,b['sample_ids']),'ID hidden non coerenti.');pred=b['y_pred']
    else:
        require(name=='ridge_history_calibrated','Endpoint hidden non previsto.')
        x,l=ridge_inputs(ds);pred=predict_quantiles(ridge['history'],x[...,:len(H)],l,bank)
    # Verifica finitezza, assenza di quantile crossing e forma attesa, poi salva `predictions.npz` e `session.json`.
    require(np.isfinite(pred).all() and (np.diff(pred,axis=-1)>=0).all() and pred.shape==(len(ids),3,3,3),'Output hidden non valido.')
    dest.mkdir(parents=True,exist_ok=False);np.savez_compressed(dest/'predictions.npz',sample_ids=ids,y_pred=pred)
    write_json(dest/'session.json',dict(schema=f.HIDDEN_SESSION_SCHEMA,status='completed',final_sha256=digest,
               endpoint=name,n_windows=len(ids),artifact_sha256=sha256(dest/'predictions.npz'),format='internal_raw_quantiles_with_sample_ids',
               **f.frozen_metric_identity()))
    print('Hidden predict completato; formato consegna docente da confermare.')