"""P.5.6: confine fra selezione, calibrazione e valutazione ufficiale.

Gate di processo, non sandbox o firma crittografica. Nessun accesso ai dati
ufficiali nelle funzioni di verifica dei manifest e di freeze.
"""
from __future__ import annotations

import hashlib
import math
from pathlib import Path
import shutil

import numpy as np
import torch

from Modelli.pipeline import require, read_json, write_json, sha256, load_fixed_checkpoint
from Modelli.experiment_manifest import MANIFEST_SHA256, SUBSET_SEED, load_manifest
from Modelli.advanced_protocol import require_general_checkpoint
from src.config import PROJECT_ROOT, DATA_DIR

PLAN = PROJECT_ROOT / 'configs/experiment_plan.json'
APPROVAL_SCHEMA = 'greenearthnet.selection_approval.v1'
CAMPAIGN_SCHEMA = 'greenearthnet.campaign_summary.v1'
SELECTION_SCHEMA = 'greenearthnet.selection_freeze.v1'
FINAL_SCHEMA = 'greenearthnet.final_freeze.v1'
OFFICIAL = ('val_id', 'ood_s', 'ood_t')
OFFICIAL_COUNTS = {'val_id': 3336, 'ood_s': 25576, 'ood_t': 6511}
SEEDS = ('42', '43', '44')
FAMILIES = ('cnn_grud', 'tft', 'gru_compact', 'tsmixer')
BASELINES = ('persistence', 'persistence_prob', 'ridge_history_point',
             'ridge_history_oof', 'ridge_weather_future_point')
POINT_ONLY = frozenset(('persistence', 'ridge_history_point', 'ridge_weather_future_point'))
CONVENTIONS = {'mase': 'relmae_persistence', 'crps': 'three_quantile_wis',
               'dataset_counts': OFFICIAL_COUNTS, 'hidden_export': 'raw_quantiles_with_sample_ids'}


def protocol_identity(*, clean=True):
    """Include gli script/plan oltre al code hash dei checkpoint neurali."""
    from Modelli.training import code_identity
    code = code_identity()
    require(not clean or (code['commit'] and code['dirty'] is False),
            'Campagna scientifica e freeze richiedono un worktree committato e pulito.')
    paths = sorted([*PROJECT_ROOT.glob('scripts/*.py'), *PROJECT_ROOT.glob('configs/*.json'),
                    PROJECT_ROOT/'requirements.txt'])
    h = hashlib.sha256()
    h.update(code['code_sha256'].encode())
    for p in paths:
        h.update(str(p.relative_to(PROJECT_ROOT)).encode()+b'\0'+bytes.fromhex(sha256(p)))
    return {'code_sha256': code['code_sha256'], 'protocol_sha256': h.hexdigest(),
            'plan_sha256': sha256(PLAN), 'commit': code['commit']}


def expected_provenance(manifest, role):
    """Identita' completa di una popolazione non-debug, nello schema contracts."""
    p = manifest['partitions'][role]
    split = 'train' if role == 'fit' else 'train_val_'+role[-1]
    result = dict(split=split, n_windows=p['n_windows'], ids_sha256=p['ids_sha256'],
                  split_policy=manifest['split_policy'], scaler_source='fit_only')
    if role.startswith('calibration_'):
        result['areas'] = p['areas']
    return result


def expected_endpoints(families):
    require(len(families)==2 and len(set(families))==2 and set(families)<=set(FAMILIES),
            'Due famiglie finaliste distinte richieste.')
    return [*BASELINES, 'ridge_history_calibrated',
            *[name for m in sorted(families) for name in (m, m+'_calibrated')]]


def external_file(path):
    p = Path(path).expanduser().resolve()
    root = Path(DATA_DIR).resolve()
    require(p.is_file() and not p.is_relative_to(root), 'Artefatto inesistente o dentro DATA.')
    return p


def pin_external(paths):
    return {str(p): sha256(p) for p in sorted({external_file(p) for p in paths})}


def check_external(record):
    require(isinstance(record, dict) and record, 'Evidenze sorgente mancanti.')
    for path, digest in record.items():
        require(str(external_file(path)) == path and sha256(path)==digest,
                f'Evidenza sorgente alterata: {path}')


def pin_local(root, paths):
    root = Path(root).resolve()
    result = {}
    for p in paths:
        path = (root/p).resolve()
        require(path.is_file() and path.is_relative_to(root), 'Artefatto fuori dal freeze.')
        result[path.relative_to(root).as_posix()] = sha256(path)
    return dict(sorted(result.items()))


def check_local(root, record):
    require(isinstance(record, dict) and record, 'Manifest artefatti vuoto.')
    require(pin_local(root, record)==record, 'Hash o percorsi degli artefatti congelati non coincidono.')


def copy_verified(source, target, digest):
    source = external_file(source)
    require(sha256(source)==digest and not target.exists(), 'Sorgente alterata o destinazione esistente.')
    target.parent.mkdir(parents=True, exist_ok=True)
    with source.open('rb') as src, target.open('xb') as dst:
        shutil.copyfileobj(src,dst)
    require(sha256(target)==digest, 'Copia non identica alla sorgente.')


def check_identity(record, current):
    for key in ('code_sha256','protocol_sha256','plan_sha256'):
        require(record.get(key)==current[key], f'Identita protocollo diversa: {key}')


def read_approval(path, current):
    path = external_file(path)
    a = read_json(path)
    require(a.get('schema')==APPROVAL_SCHEMA and a.get('decision')=='approve_selection_freeze',
            'Approvazione esplicita della selezione richiesta.')
    people = a.get('approved_by', [])
    require(isinstance(people,list) and len(people)>=3 and all(isinstance(p,str) and p.strip() for p in people)
            and len({p.strip().casefold() for p in people})==len(people), 'Approvazione nominale del gruppo richiesta.')
    require(isinstance(a.get('approved_on'), str) and a['approved_on'].strip() and
            isinstance(a.get('selection_reason'), str) and a['selection_reason'].strip(), 'Motivazione e data richieste.')
    require(a.get('conventions')==CONVENTIONS and a.get('conventions_confirmed') is True,
            'Confermare convenzioni metriche e snapshot prima del freeze (eventuali amendment versionati).')
    p = external_file(a['campaign_summary'])
    require(sha256(p)==a['campaign_summary_sha256'], 'Summary campagna alterato.')
    c = read_json(p)
    require(c.get('schema')==CAMPAIGN_SCHEMA and c.get('status')=='completed_internal' and
            c.get('scope')=='internal_only' and c.get('debug') is False and
            c.get('manifest_sha256')==MANIFEST_SHA256, 'Campagna M1-M4 completa e non-debug richiesta.')
    check_identity(c['identity'],current)
    require(c.get('device') in ('cpu','mps','cuda') and c.get('batch') in (128,256)
            and c.get('val_batch')==128,'Backend o budget campagna non valido.')
    require(c.get('completed_stages')==['M0','M1','M2','M3','M4'], 'Campagna incompleta.')
    require(c.get('scientific_runs')==18 and 0<c.get('scientific_epochs',0)<=264
            and 0<c.get('scientific_steps',0)<=math.ceil(81476/c['batch'])*264,
            'Budget campagna non conforme.')
    finals = c['finalists']; expected_endpoints(list(finals))
    require(all(set(v)==set(SEEDS) for v in finals.values()), 'Repliche seed 42,43,44 obbligatorie.')
    allowed = {m+'_calibrated' for m in finals}|{'ridge_history_calibrated'}
    require(a.get('designated_endpoint') in allowed, 'Endpoint probabilistico di consegna non autorizzato.')
    require(isinstance(c.get('inputs'),dict) and c['inputs'], 'Evidenze M0-M4 mancanti.')
    check_external(c['inputs'])
    return a,c,p


def validate_full_checkpoint(ck, manifest, current, scaler, model, seed, batch, device):
    require_general_checkpoint(ck)
    require(ck.get('debug') is False and ck.get('name')==model and model in FAMILIES,
            'Checkpoint debug, calibrato o famiglia non autorizzata.')
    args = ck['args']; prov=ck['provenance']
    require(args.get('limit')==0 and args.get('seed')==int(seed) and args.get('model')==model and
            args.get('fixed_manifest') is True and args.get('manifest_sha256')==MANIFEST_SHA256 and
            args.get('subset_seed')==SUBSET_SEED and args.get('calibration_fraction',0)==0 and
            prov.get('experiment_manifest')=={'sha256':MANIFEST_SHA256,'subset_seed':SUBSET_SEED},
            'Ricetta o seed non conforme al manifest.')
    require(ck['code']['code_sha256']==current['code_sha256'] and ck['scaler']==scaler,
            'Checkpoint con codice o scaler diverso.')
    require(prov['train']==expected_provenance(manifest,'fit') and
            prov['validation']=={'train_val_'+s:expected_provenance(manifest,'selection_'+s) for s in ('s','t')} and
            prov['calibration_reserved']=={'train_val_'+s:expected_provenance(manifest,'calibration_'+s) for s in ('s','t')},
            'Checkpoint senza fit/selection/calibration completi e canonici.')
    require(args.get('epochs')==20 and args.get('patience')==5 and args.get('lr_patience')==2
            and args.get('lr_factor')==.5 and args.get('fixed_budget',False) is False and
            args.get('val_reduction')=='equal' and args.get('lr') in (.001,.0005) and
            args.get('wd')==.0001 and args.get('dropout')==.1 and args.get('batch')==batch and
            args.get('val_batch')==128 and args.get('num_workers')==0 and args.get('device')==device,
            'Ricetta finalista M3/M4 non conforme al budget.')
    from Modelli.ablations import validate_ablation
    validate_ablation(model,args.get('ablation','none'))
    allowed = {
        'cnn_grud': ((128, 64), (96, 48)),
        'tft': ((64, 1), (48, 1)),
        'gru_compact': ((64,), (32,)),
        'tsmixer': ((64, 4, 128), (32, 3, 64)),
    }
    keys = {
        'cnn_grud': ('hidden', 'channels'),
        'tft': ('hidden', 'heads'),
        'gru_compact': ('hidden',),
        'tsmixer': ('hidden', 'n_blocks', 'ff_dim'),
    }
    require(tuple(args.get(k) for k in keys[model]) in allowed[model] and
            (model!='cnn_grud' or args.get('kernel')==5),'Capacita finalista non conforme.')
    return {k:args[k] for k in ('model','ablation','hidden','lr','batch','val_batch','wd','dropout',
                               'epochs','patience','lr_patience','lr_factor','device','fixed_budget') if k in args} | {
           k:args[k] for k in ('channels','kernel','heads','n_blocks','ff_dim') if k in args}


def validate_history(ck, history, manifest, batch, selection_counts=None):
    require(isinstance(history,list) and 1<=len(history)<=20 and
            [r['epoch'] for r in history]==list(range(1,len(history)+1)), 'History non completa.')
    steps = math.ceil(manifest['partitions']['fit']['n_windows']/batch)
    for r in history:
        tr=r['train']; va=r['validation']
        require(tr['optimizer_steps']==steps and tr['skipped_batches']==0 and tr['n_valid']==9*manifest['partitions']['fit']['n_windows']
                and set(va)=={'train_val_s','train_val_t'} and r['selection_reduction']=='equal' and
                r['fixed_budget'] is False, 'History non conforme al fit completo.')
        for s in ('s','t'):
            v=va['train_val_'+s]
            require(v['optimizer_steps']==0 and v['skipped_batches']==0 and v['n_valid']==(selection_counts['train_val_'+s] if selection_counts is not None else 9*manifest['partitions']['selection_'+s]['n_windows']),
                    'History selection non conforme.')
        require(all(math.isfinite(float(x)) for x in [tr['loss'],r['selection_loss'],r['lr_used'],r['lr'],*[v['loss'] for v in va.values()]])
                and math.isclose(r['selection_loss'], sum(v['loss'] for v in va.values())/2, rel_tol=1e-10), 'Loss non coerenti.')
    best=min(history,key=lambda r:r['selection_loss'])
    require(ck['epoch']==best['epoch'] and ck['validation']==best, 'Checkpoint diverso dal best epoch registrato.')
    require(len(history)==20 or len(history)-best['epoch']>=5,'Training interrotto prima del criterio di early stopping.')


def verify_finalist_run(folder, manifest, current, scaler, populations, model, seed, batch, device):
    from scripts.run_advanced_evaluation import verify_record
    folder=Path(folder).resolve(); ckpath=external_file(folder/'best.pt')
    ck=load_fixed_checkpoint(ckpath)
    recipe=validate_full_checkpoint(ck,manifest,current,scaler,model,seed,batch,device)
    validate_history(ck,read_json(folder/'history.json'),manifest,batch,
                     {s:int(p['valid'].sum()) for s,p in populations.items()})
    require(read_json(folder/'scaler.json')==scaler and sha256(folder/'split_manifest.json')==MANIFEST_SHA256 and
            read_json(folder/'calibration_reserved.json')==ck['provenance']['calibration_reserved'], 'Artefatti del run incoerenti.')
    pins=pin_external(folder/f for f in ('best.pt','history.json','scaler.json','split_manifest.json','calibration_reserved.json'))
    for split,population in populations.items():
        _,report,inputs=verify_record(folder,model,split,population,scaler,current['code_sha256'],pins[str(ckpath)],ck['provenance']['train'])
        require(report['metadata']['device'].split(':')[0]==device,'Backend report diverso.')
        pins.update(inputs)
    return ck,recipe,pins


def read_selection(path, digest, *, current=None, verify_sources=True):
    path=external_file(path)
    require(len(digest)==64 and sha256(path)==digest, 'SHA256 del freeze selezione non coincide.')
    s=read_json(path)
    require(s.get('schema')==SELECTION_SCHEMA and s.get('scope')=='internal_only' and s.get('debug') is False
            and s.get('manifest_sha256')==MANIFEST_SHA256,'Freeze selezione non valido.')
    current=protocol_identity() if current is None else current
    check_identity(s['identity'],current)
    require(s['endpoints']==expected_endpoints(list(s['finalists'])) and
            s['designated_endpoint'] in {m+'_calibrated' for m in s['finalists']}|{'ridge_history_calibrated'},'Lista endpoint non conforme.')
    require(s.get('conventions')==CONVENTIONS,'Convenzioni non conformi.')
    files={'approval.json','campaign_summary.json','scaler.json','ridge.json','persistence_prob.json','split_manifest.json','experiment_plan.json'}
    files|={f'{m}.pt' for m in s['finalists']}
    require(set(s['artifacts'])==files, 'Artifact set della selezione incompleto.')
    check_local(path.parent,s['artifacts'])
    require(sha256(path.parent/'split_manifest.json')==MANIFEST_SHA256 and
            sha256(path.parent/'experiment_plan.json')==current['plan_sha256'], 'Manifest o plan congelato diverso.')
    if verify_sources:check_external(s['source_evidence'])
    return path,s


def validate_calibration_record(derived, parent, parent_digest, selection_digest):
    """La calibrazione modifica solo i metadati/fattori, non i pesi o la ricetta."""
    from Modelli.calibration import SCHEME, NOMINAL
    from src.config import TARGET_NAMES, QUANTILES
    c=derived.get('calibration')
    require(isinstance(c,dict) and c.get('scheme')==SCHEME and c.get('nominal')==NOMINAL
            and c.get('scale')=='raw' and c.get('target_names')==list(TARGET_NAMES) and c.get('quantiles')==list(QUANTILES)
            and c.get('fit')==parent['provenance']['calibration_reserved']
            and len(c.get('n_valid',[]))==3 and all(type(n) is int and n>0 for n in c['n_valid'])
            and c.get('parent_sha256')==parent_digest and
            c.get('selection_freeze_sha256')==selection_digest,'Provenienza del calibratore non valida.')
    require(set(derived)==set(parent) and all(derived[k]==parent[k] for k in parent if k not in ('calibration','model')) and
            set(derived['model'])==set(parent['model']) and
            all(torch.equal(v,parent['model'][k]) for k,v in derived['model'].items()),'Il calibratore ha alterato il parent.')
    k=np.asarray(c.get('factors'),dtype=float)
    require(k.shape==(3,) and np.isfinite(k).all() and (k>=0).all(), 'Fattori non validi.')


def read_final(path, digest, *, current=None, verify_sources=True, require_complete=True):
    path=external_file(path)
    require(len(digest)==64 and sha256(path)==digest,'SHA256 del freeze finale non coincide.')
    f=read_json(path)
    if require_complete:
        session=read_json(path.parent/'session.json')
        require(session.get('status')=='completed' and session.get('final_sha256')==digest and
                session.get('selection_sha256')==f.get('selection_sha256'), 'Calibrazione non completata.')
    require(f.get('schema')==FINAL_SCHEMA and f.get('debug') is False and f.get('scope')=='official_frozen'
            and f.get('splits')==list(OFFICIAL) and f.get('manifest_sha256')==MANIFEST_SHA256,'Freeze finale non valido.')
    current=protocol_identity() if current is None else current
    check_identity(f['identity'],current)
    sp,s=read_selection(f['selection_path'],f['selection_sha256'],current=current,verify_sources=verify_sources)
    lock=read_json(sp.parent/'calibration_started.json')
    require(lock=={'selection_sha256':f['selection_sha256'],'calibration_dir':str(path.parent)},
            'Tentativo calibration non autorizzato.')
    require(f['endpoints']==s['endpoints'] and f['designated_endpoint']==s['designated_endpoint']
            and f['device']==s['device'] and f['val_batch']==s['val_batch'],'Endpoint, device o batch modificati dopo freeze.')
    files={'ridge_calibration.json','calibration_metrics.csv','calibration_predictions.npz'}|{m+'_calibrated.pt' for m in s['finalists']}
    require(set(f['artifacts'])==files,'Artifact set calibrato incompleto.')
    check_local(path.parent,f['artifacts'])
    for m in s['finalists']:
        parent=torch.load(sp.parent/f'{m}.pt',map_location='cpu',weights_only=True)
        derived=torch.load(path.parent/f'{m}_calibrated.pt',map_location='cpu',weights_only=True)
        validate_calibration_record(derived,parent,s['artifacts'][m+'.pt'],f['selection_sha256'])
    manifest=load_manifest()
    bank=read_json(path.parent/'ridge_calibration.json')
    require(bank.get('scheme')=='ridge_reserved_residual_quantiles_v1' and bank.get('parent_sha256')==s['artifacts']['ridge.json'] and bank.get('selection_freeze_sha256')==f['selection_sha256']
            and bank.get('fit')=={s:expected_provenance(manifest,'calibration_'+s[-1]) for s in ('train_val_s','train_val_t')},'Banca Ridge non coerente con reservation.')
    offsets=np.asarray(bank.get('offsets'),dtype=float)
    require(offsets.shape==(3,3,3) and np.isfinite(offsets).all() and (np.diff(offsets,axis=-1)>=0).all()
            and bank.get('quantiles')==[.1,.5,.9], 'Banca Ridge non valida.')
    verify_calibration_artifact(path.parent,sp.parent,s,bank,f['selection_sha256'],manifest)
    return path,f,sp,s


def verify_calibration_artifact(root,parent_root,selection,bank,digest,manifest):
    """Ricalcola fattori e banca dai soli residui di calibration esportati."""
    from Modelli.calibration import fit_interval_scale, scale_intervals
    from src.Eval.ridge import hash_ids
    with np.load(root/'calibration_predictions.npz',allow_pickle=False) as z:
        roles=('calibration_s','calibration_t')
        for role in roles:
            expected=manifest['partitions'][role]
            ids=z[role+'__ids']
            require(len(ids)==len(set(ids.tolist()))==expected['n_windows'] and hash_ids(ids)==expected['ids_sha256'],
                    'ID calibration diversi dal manifest.')
        joined=lambda key:np.concatenate([z[r+'__'+key] for r in roles])
        y,valid,last=joined('y'),joined('valid'),joined('last')
        require(((valid==0)|(valid==1)).all(),'Maschera calibration non binaria.')
        for m in selection['finalists']:
            ck=torch.load(root/(m+'_calibrated.pt'),map_location='cpu',weights_only=True)
            c=ck['calibration'];pred=joined(m)
            factors,counts=fit_interval_scale(dict(y_pred=pred,y_true=y,target_valid=valid))
            require(c['factors']==factors and c['n_valid']==counts and c['fit']==ck['provenance']['calibration_reserved'],
                    'Fattori non riproducibili dalla calibration riservata.')
            # Calcolo CPU per verifica: tolleranza solo sulle semilarghezze fra backend.
            adjusted=joined(m+'_calibrated')
            expected=scale_intervals(torch.as_tensor(pred),factors).numpy()
            require(np.array_equal(pred[...,1],adjusted[...,1]) and
                    np.allclose(adjusted,expected,rtol=1e-6,atol=1e-7),'Intervalli calibrati incoerenti.')
        point=joined('ridge_history_point')[...,1]
        recomputed=ridge_calibration_bank(dict(y=y,valid=valid,last=last),point,fit=bank['fit'],
                        parent_digest=sha256(parent_root/'ridge.json'),selection_digest=digest)
        require(recomputed==bank,'Banca Ridge non riproducibile dalla calibration riservata.')


def ridge_calibration_bank(data, point, *, fit, parent_digest, selection_digest):
    y=np.asarray(data['y'],dtype=np.float64); valid=np.asarray(data['valid'],dtype=bool)
    last=np.asarray(data['last'],dtype=np.float64); point=np.asarray(point,dtype=np.float64)
    require(y.shape==valid.shape==point.shape and y.shape[1:]==(3,3) and last.shape==(len(y),3)
            and np.isfinite(y[valid]).all() and np.isfinite(point).all(),'Array calibration Ridge non validi.')
    offsets=np.zeros((3,3,3)); counts=np.zeros((3,3),dtype=int)
    for h in range(3):
        for j in range(3):
            m=valid[:,h,j]&np.isfinite(last[:,j]); require(m.any(),'Residui calibration assenti.')
            offsets[h,j]=np.quantile(y[m,h,j]-point[m,h,j],[.1,.5,.9]); counts[h,j]=m.sum()
    return dict(quantiles=[.1,.5,.9],offsets=offsets.tolist(),counts=counts.tolist(),fit=fit,
                parent_sha256=parent_digest,selection_freeze_sha256=selection_digest,
                scheme='ridge_reserved_residual_quantiles_v1')