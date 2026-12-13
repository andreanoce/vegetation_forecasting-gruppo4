"""P.5.6: confine fra selezione, calibrazione e valutazione ufficiale.
Gate di processo, non sandbox o firma crittografica. Nessun accesso ai dati
ufficiali nelle funzioni di verifica dei manifest e di freeze."""

from __future__ import annotations
import hashlib
import math
from pathlib import Path
import shutil
import numpy as np
import torch
from src.evaluation.endpoints import PERSISTENCE_BASELINES, RIDGE_NAMES
from src.modeling.checkpoints import load_fixed_checkpoint
from src.modeling.registry import CAMPAIGN_MODELS as FAMILIES
from src.core.artifacts import read_json, sha256, write_json
from src.core.identity import code_identity
from src.core.validation import require
from src.protocol.experiment_manifest import (
    MANIFEST_SHA256, PLAN_PATH, SUBSET_SEED, load_manifest, load_plan, require_full_fit_support,
)
from src.protocol.advanced_protocol import require_general_checkpoint
from src.config import PROJECT_ROOT, DATA_DIR
from src.evaluation.report_schema import METRIC_SCHEMA, CONVENTIONS as METRIC_CONVENTIONS, POINT_ONLY_NAMES

# Percorso del piano sperimentale e nomi canonici degli schemi v2 operativi.
PLAN = PLAN_PATH
APPROVAL_SCHEMA = 'greenearthnet.selection_approval.v2'
CAMPAIGN_SCHEMA = 'greenearthnet.campaign_summary.v2'
SELECTION_SCHEMA = 'greenearthnet.selection_freeze.v2'
FINAL_SCHEMA = 'greenearthnet.final_freeze.v2'
CALIBRATION_SESSION_SCHEMA = 'greenearthnet.calibration_session.v2'
OFFICIAL_SESSION_SCHEMA = 'greenearthnet.official_evaluation.v2'
HIDDEN_SESSION_SCHEMA = 'greenearthnet.hidden_predict.v2'
# V1: esclusivamente ispezione read-only; non ammesso nei gate operativi.
LEGACY_APPROVAL_SCHEMA = 'greenearthnet.selection_approval.v1'
LEGACY_CAMPAIGN_SCHEMA = 'greenearthnet.campaign_summary.v1'
LEGACY_SELECTION_SCHEMA = 'greenearthnet.selection_freeze.v1'
LEGACY_FINAL_SCHEMA = 'greenearthnet.final_freeze.v1'
LEGACY_CALIBRATION_SESSION_SCHEMA = 'greenearthnet.calibration_session.v1'

# Split ufficiali, numerosità attese, seed dei finalisti, elenco baseline e convenzioni metriche congelate.
OFFICIAL = ('val_id', 'ood_s', 'ood_t')
OFFICIAL_COUNTS = {'val_id': 3336, 'ood_s': 25576, 'ood_t': 6511}
SEEDS = ('42', '43', '44')
BASELINES = (*PERSISTENCE_BASELINES, *RIDGE_NAMES)
POINT_ONLY = POINT_ONLY_NAMES
LEGACY_CONVENTIONS = {'mase': 'relmae_persistence', 'crps': 'three_quantile_wis',
                      'dataset_counts': OFFICIAL_COUNTS, 'hidden_export': 'raw_quantiles_with_sample_ids'}
CONVENTIONS = dict(METRIC_CONVENTIONS, dataset_counts=OFFICIAL_COUNTS,
                   hidden_export='raw_quantiles_with_sample_ids',
                   calibration_fit_support='declared_valid_finite_raw; Ridge requires finite anchor')


def check_metric_identity(record):
    # Verifica che un record JSON adotti esattamente lo schema metrico v2 e le convenzioni ufficiali CONVENTIONS.
    require(record.get('metric_schema') == METRIC_SCHEMA
            and record.get('conventions') == CONVENTIONS,
            'Schema o convenzioni metriche E.3.2 non conformi.')


def frozen_metric_identity():
    # Restituisce il blocco standard di identità metrica da incorporare negli artefatti congelati.
    return dict(metric_schema=METRIC_SCHEMA, conventions=CONVENTIONS,
                wis_support_ratified=True)


def check_frozen_metric_identity(record):
    # Controlla schema metrico, convenzioni e presenza della ratifica esplicita del supporto WIS.
    check_metric_identity(record)
    require(record.get('wis_support_ratified') is True,
            'Ratifica collegiale del supporto WIS richiesta.')


def protocol_identity(*, clean=True):
    """Aggiunge i requisiti runtime all'identità comune di codice e configurazioni."""
    # Richiede repository committato e worktree pulito (se clean=True) e lega `code_sha256` a `requirements.txt` e al piano.
    code = code_identity()
    require(not clean or (code['commit'] and code['dirty'] is False),
            'Campagna scientifica e freeze richiedono un worktree committato e pulito.')
    h = hashlib.sha256()
    h.update(code['code_sha256'].encode())
    h.update(b'requirements.txt\0' + bytes.fromhex(sha256(PROJECT_ROOT / 'requirements.txt')))
    return {'code_sha256': code['code_sha256'], 'protocol_sha256': h.hexdigest(),
            'plan_sha256': sha256(PLAN), 'commit': code['commit']}


def expected_provenance(manifest, role):
    """Identita' completa di una popolazione non-debug, nello schema contracts."""
    # Ricava dal manifest congelato il dizionario di provenienza atteso per fit, selection o calibration.
    p = manifest['partitions'][role]
    split = 'train' if role == 'fit' else 'train_val'
    result = dict(split=split, n_windows=p['n_windows'], ids_sha256=p['ids_sha256'],
                  split_policy=manifest['split_policy'], scaler_source='fit_only')
    if role == 'calibration':
        result['areas'] = p['areas']
    return result


def expected_endpoints(families, *, include_ensemble=True):
    # Costruisce la lista canonica di endpoint da valutare: baseline, Ridge calibrata, 2 finalisti (raw + calibrati) ed ensemble.
    require(len(families)==2 and len(set(families))==2 and set(families)<=set(FAMILIES),
            'Due famiglie finaliste distinte richieste.')
    endpoints = [*BASELINES, 'ridge_history_calibrated',
                 *[name for m in sorted(families) for name in (m, m+'_calibrated')]]
    if include_ensemble:
        endpoints.extend(('ensemble', 'ensemble_calibrated'))
    return endpoints


def external_file(path):
    # Risolve un file artefatto verificando che esista e non risieda dentro la directory DATA.
    p = Path(path).expanduser().resolve()
    root = Path(DATA_DIR).resolve()
    require(p.is_file() and not p.is_relative_to(root), 'Artefatto inesistente o dentro DATA.')
    return p


def pin_external(paths):
    # Calcola una mappa ordinata {percorso_assoluto: sha256} su un insieme di file esterni a DATA.
    return {str(p): sha256(p) for p in sorted({external_file(p) for p in paths})}


def check_external(record):
    # Ricontrolla che tutti i file pin-nati in `record` esistano ancora al percorso canonico con lo stesso SHA-256.
    require(isinstance(record, dict) and record, 'Evidenze sorgente mancanti.')
    for path, digest in record.items():
        require(str(external_file(path)) == path and sha256(path)==digest,
                f'Evidenza sorgente alterata: {path}')


def pin_local(root, paths):
    # Calcola {percorso_relativo_posix: sha256} per file interni alla cartella di freeze, vietando '..' e symlink.
    root = Path(root).resolve()
    result = {}
    for p in paths:
        name = Path(p)
        require(not name.is_absolute() and '..' not in name.parts, 'Artefatto fuori dal freeze.')
        path = root / name
        require(path.is_file() and path.resolve() == path, 'Artefatto fuori dal freeze o tramite link.')
        result[name.as_posix()] = sha256(path)
    return dict(sorted(result.items()))


def check_local(root, record):
    # Verifica che tutti i file locali congelati nella directory `root` abbiano esattamente gli hash registrati in `record`.
    require(isinstance(record, dict) and record, 'Manifest artefatti vuoto.')
    require(pin_local(root, record)==record, 'Hash o percorsi degli artefatti congelati non coincidono.')


def copy_verified(source, target, digest):
    # Copia un file sorgente in modalità esclusiva verificando lo SHA-256 sia prima sia dopo la copia.
    source = external_file(source)
    require(sha256(source)==digest and not target.exists(), 'Sorgente alterata o destinazione esistente.')
    target.parent.mkdir(parents=True, exist_ok=True)
    with source.open('rb') as src, target.open('xb') as dst:
        shutil.copyfileobj(src,dst)
    require(sha256(target)==digest, 'Copia non identica alla sorgente.')


def check_identity(record, current):
    # Confronta i tre hash di identità del protocollo (codice, protocollo+requirements e piano sperimentale).
    for key in ('code_sha256','protocol_sha256','plan_sha256'):
        require(record.get(key)==current[key], f'Identita protocollo diversa: {key}')


def check_group_approval(record, *, reason_key):
    # Impone la firma nominale di almeno 3 membri distinti (case-insensitive), una data e una motivazione non vuote.
    people = record.get('approved_by', [])
    require(isinstance(people, list) and len(people) >= 3
            and all(isinstance(person, str) and person.strip() for person in people)
            and len({person.strip().casefold() for person in people}) == len(people),
            'Approvazione nominale del gruppo richiesta.')
    date, reason = record.get('approved_on'), record.get(reason_key)
    require(isinstance(date, str) and date.strip() and isinstance(reason, str) and reason.strip(),
            'Motivazione e data richieste.')


def _validate_approval(a):
    # Valida un file `approval.json` v2: decisione positiva, firme del gruppo, identità metrica e conferma delle convenzioni.
    require(a.get('schema')==APPROVAL_SCHEMA and a.get('decision')=='approve_selection_freeze',
            'Approvazione esplicita della selezione v2 richiesta.')
    check_group_approval(a, reason_key='selection_reason')
    check_frozen_metric_identity(a)
    require(a.get('conventions_confirmed') is True,
            'Confermare convenzioni metriche e snapshot prima del freeze (eventuali amendment versionati).')


def _validate_campaign(c, a, current):
    # Verifica che `campaign_summary.json` sia completo (M0–M4), non-debug, entro il budget e coerente con l'approvazione.
    require(c.get('schema')==CAMPAIGN_SCHEMA and c.get('metric_schema')==METRIC_SCHEMA
            and c.get('status')=='completed_internal' and c.get('scope')=='internal_only'
            and c.get('debug') is False and c.get('manifest_sha256')==MANIFEST_SHA256,
            'Campagna M1-M4 v2 con metriche E.3.2, completa e non-debug richiesta.')
    check_identity(c['identity'],current)
    require(c.get('device') in ('cpu','mps','cuda') and c.get('batch') in (128,256)
            and c.get('val_batch')==128,'Backend o budget campagna non valido.')
    require(c.get('completed_stages')==['M0','M1','M2','M3','M4'], 'Campagna incompleta.')
    # Controlla il rispetto dei massimali di run, epoche e step definiti in `experiment_plan.json`.
    budget = load_plan()['budget']
    require(c.get('scientific_runs')==budget['general_runs_max']
            and 0<c.get('scientific_epochs',0)<=budget['general_epochs_max']
            and 0<c.get('scientific_steps',0)<=budget['general_steps_max'][str(c['batch'])],
            'Budget campagna non conforme.')
    # Verifica la presenza di 2 finalisti distinti con tutte e 3 le repliche (42, 43, 44) e l'ammissibilità dell'endpoint designato.
    finals = c['finalists']; expected_endpoints(list(finals))
    require(all(set(v)==set(SEEDS) for v in finals.values()), 'Repliche seed 42,43,44 obbligatorie.')
    allowed = {m+'_calibrated' for m in finals}|{'ridge_history_calibrated', 'ensemble_calibrated'}
    require(a.get('designated_endpoint') in allowed, 'Endpoint probabilistico di consegna non autorizzato.')
    require(isinstance(c.get('inputs'),dict) and c['inputs'], 'Evidenze M0-M4 mancanti.')


def read_approval(path, current):
    # Legge e valida l'approvazione del gruppo, il `campaign_summary.json` referenziato e tutti i suoi input pin-nati.
    path = external_file(path)
    a = read_json(path)
    _validate_approval(a)
    p = external_file(a['campaign_summary'])
    require(sha256(p)==a['campaign_summary_sha256'], 'Summary campagna alterato.')
    c = read_json(p)
    _validate_campaign(c, a, current)
    check_external(c['inputs'])
    return a,c,p


def validate_full_checkpoint(ck, manifest, current, scaler, model, seed, batch, device):
    # Controlla che un checkpoint finalista M3/M4 rispetti integralmente manifest, codice, scaler, ricetta, ablation e capacità ammesse.
    require_general_checkpoint(ck)
    require(ck.get('debug') is False and ck.get('name')==model and model in FAMILIES,
            'Checkpoint debug, calibrato o famiglia non autorizzata.')
    args = ck['args']; prov=ck['provenance']
    require(args.get('run_scope')=='campaign' and args.get('limit')==0 and
            args.get('seed')==int(seed) and args.get('model')==model and
            args.get('fixed_manifest') is True and args.get('manifest_sha256')==MANIFEST_SHA256 and
            args.get('subset_seed')==SUBSET_SEED and args.get('calibration_fraction',0)==0 and
            prov.get('experiment_manifest')=={'sha256':MANIFEST_SHA256,'subset_seed':SUBSET_SEED},
            'Ricetta o seed non conforme al manifest.')
    require(ck['code']['code_sha256']==current['code_sha256'] and ck['scaler']==scaler,
            'Checkpoint con codice o scaler diverso.')
    require(prov['train']==expected_provenance(manifest,'fit') and
            prov['validation']=={'train_val':expected_provenance(manifest,'selection')} and
            prov['calibration_reserved']=={'train_val':expected_provenance(manifest,'calibration')},
            'Checkpoint senza fit/selection/calibration completi e canonici.')
    # Verifica gli iperparametri di addestramento previsti dal budget M3/M4 (20 epoche max, patience 5, lr in {1e-3, 5e-4}).
    require(args.get('epochs')==20 and args.get('patience')==5 and args.get('lr_patience')==2
            and args.get('lr_factor')==.5 and args.get('fixed_budget',False) is False and
            args.get('val_reduction')=='equal' and args.get('lr') in (.001,.0005) and
            args.get('wd')==.0001 and args.get('dropout')==.1 and args.get('batch')==batch and
            args.get('val_batch')==128 and args.get('num_workers')==0 and args.get('device')==device,
            'Ricetta finalista M3/M4 non conforme al budget.')
    # Verifica la validità dell'ablation e che la configurazione di capacità rientri tra quella base e quella ridotta del piano.
    from src.modeling.ablations import validate_ablation
    validate_ablation(model,args.get('ablation','none'))
    allowed = {'cnn_grud':((128,64),(96,48)), 'tft':((64,1),(48,1)), 'gru_compact':((64,),(32,)),
               'tsmixer':((64,4,128),(32,3,64)), 'tcn_delay':((64,3,128),(32,3,64))}
    keys = {'cnn_grud':('hidden','channels'),'tft':('hidden','heads'),'gru_compact':('hidden',),
            'tsmixer':('hidden','n_blocks','ff_dim'), 'tcn_delay':('hidden','n_blocks','ff_dim')}
    require(tuple(args.get(k) for k in keys[model]) in allowed[model] and
            (model!='cnn_grud' or args.get('kernel')==5) and
            (model!='tcn_delay' or (args.get('taps', 5)==5 and args.get('max_delay', 30)==30
                                    and args.get('stem_mult', 2)==2 and args.get('delay_sigma', 1.0)==1.0)),
            'Capacita finalista non conforme.')
    # Restituisce il dizionario canonico della ricetta del finalista (per confrontare la coerenza tra i 3 seed).
    return {k:args[k] for k in ('model','ablation','hidden','lr','batch','val_batch','wd','dropout',
                               'epochs','patience','lr_patience','lr_factor','device','fixed_budget') if k in args} | {
           k:args[k] for k in ('channels','kernel','heads','n_blocks','ff_dim',
                               'taps','max_delay','stem_mult','delay_sigma') if k in args}


def validate_history(ck, history, manifest, batch, selection_counts=None):
    # Verifica la history di un run M3/M4: epoche consecutive, supporto fit/selection completo, finitezza, best epoch ed early stopping.
    require(isinstance(history,list) and 1<=len(history)<=20 and
            [r['epoch'] for r in history]==list(range(1,len(history)+1)), 'History non completa.')
    steps = math.ceil(manifest['partitions']['fit']['n_windows']/batch)
    for r in history:
        tr=r['train']; va=r['validation']
        require_full_fit_support(tr['n_valid'], manifest['partitions']['fit']['n_windows'])
        require(tr['optimizer_steps']==steps and tr['skipped_batches']==0
                and set(va)=={'train_val'} and r['selection_reduction']=='equal' and
                r['fixed_budget'] is False, 'History non conforme al fit completo.')
        v=va['train_val']
        require(v['optimizer_steps']==0 and v['skipped_batches']==0 and v['n_valid']==(selection_counts['train_val'] if selection_counts is not None else 9*manifest['partitions']['selection']['n_windows']),
                'History selection non conforme.')
        require(all(math.isfinite(float(x)) for x in [tr['loss'],r['selection_loss'],r['lr_used'],r['lr'],*[v['loss'] for v in va.values()]])
                and math.isclose(r['selection_loss'], sum(v['loss'] for v in va.values())/len(va), rel_tol=1e-10), 'Loss non coerenti.')
    best=min(history,key=lambda r:r['selection_loss'])
    require(ck['epoch']==best['epoch'] and ck['validation']==best, 'Checkpoint diverso dal best epoch registrato.')
    require(len(history)==20 or len(history)-best['epoch']>=5,'Training interrotto prima del criterio di early stopping.')


def verify_finalist_run(folder, manifest, current, scaler, populations, model, seed, batch, device):
    # Verifica un'intera cartella di run finalista (checkpoint, history, artefatti ausiliari e report su selection) e ne pinna gli hash.
    from src.evaluation.advanced_sessions import verify_record
    folder=Path(folder).resolve(); ckpath=external_file(folder/'best.pt')
    ck=load_fixed_checkpoint(ckpath)
    recipe=validate_full_checkpoint(ck,manifest,current,scaler,model,seed,batch,device)
    validate_history(ck,read_json(folder/'history.json'),manifest,batch,
                     {s:int(p['valid'].sum()) for s,p in populations.items()})
    require(read_json(folder/'scaler.json')==scaler and sha256(folder/'split_manifest.json')==MANIFEST_SHA256 and
            read_json(folder/'calibration_reserved.json')==ck['provenance']['calibration_reserved'], 'Artefatti del run incoerenti.')
    pins=pin_external(folder/f for f in ('best.pt','history.json','scaler.json','split_manifest.json','calibration_reserved.json'))
    for split,population in populations.items():
        _,report,inputs=verify_record(folder,model,split,population,scaler,current['code_sha256'],pins[str(ckpath)],ck['provenance']['train'],allow_legacy=False)
        require(report['metadata']['device'].split(':')[0]==device,'Backend report diverso.')
        pins.update(inputs)
    return ck,recipe,pins


def _check_frozen_approval(path, s, current):
    # Le copie pin-nate devono ancora rappresentare l'approvazione effettiva,
    # non soltanto due file con hash formalmente validi.
    a=read_json(path.parent/'approval.json')
    c=read_json(path.parent/'campaign_summary.json')
    _validate_approval(a)
    require(sha256(path.parent/'campaign_summary.json')==a['campaign_summary_sha256'],
            'Summary congelato diverso da quello approvato.')
    _validate_campaign(c,a,current)
    # Controlla che il freeze di selezione coincida con l'approvazione su endpoint designato, device, batch e finalisti.
    require(s['designated_endpoint']==a['designated_endpoint']
            and all(s.get(k)==c[k] for k in ('device','batch','val_batch'))
            and set(s['finalists'])==set(c['finalists']),
            'Selezione diversa dalla campagna approvata.')
    for model,runs in s['finalists'].items():
        require(set(runs)==set(SEEDS), 'Repliche nel freeze incomplete.')
        for seed,rec in runs.items():
            require(Path(rec['run']).resolve()==Path(c['finalists'][model][seed]).resolve(),
                    'Run congelato diverso dalla campagna approvata.')
        require(runs['42']['checkpoint_sha256']==s['artifacts'][model+'.pt'],
                'Checkpoint seed42 congelato diverso dal run.')
    # Verifica che l'approvazione sorgente, il summary e tutte le evidenze della campagna siano effettivamente pin-nate in `source_evidence`.
    pins=s['source_evidence']
    require(pins.get(str(Path(s['approval_path']).expanduser().resolve()))==s['artifacts']['approval.json'],
            'Approvazione congelata diversa dalla sorgente pin-nata.')
    require(pins.get(str(Path(a['campaign_summary']).expanduser().resolve()))==a['campaign_summary_sha256']
            and all(pins.get(p)==h for p,h in c['inputs'].items()),
            'Evidenze della campagna non pin-nate nel freeze.')


def _read_selection(path, digest, *, current=None, verify_sources=True, legacy=False):
    # Verifica un `selection_freeze.json` (v2 operativo oppure v1 legacy in sola lettura) controllando hash, schema, endpoint e artefatti locali.
    path=external_file(path)
    require(len(digest)==64 and sha256(path)==digest, 'SHA256 del freeze selezione non coincide.')
    s=read_json(path)
    schema=LEGACY_SELECTION_SCHEMA if legacy else SELECTION_SCHEMA
    require(s.get('schema')==schema and s.get('scope')=='internal_only' and s.get('debug') is False,
            'Freeze selezione non valido o legacy non operativo.')
    if not legacy:
        require(s.get('manifest_sha256')==MANIFEST_SHA256, 'Manifest selezione diverso dal manifest corrente.')
    if legacy:
        # Non attestare equivalenza con il codice corrente; verifica storico/immutabilita'.
        require('metric_schema' not in s and s.get('conventions')==LEGACY_CONVENTIONS,
                'Convenzioni storiche non conformi.')
        current=s['identity'] if current is None else current
    else:
        check_frozen_metric_identity(s)
        current=protocol_identity() if current is None else current
    check_identity(s['identity'],current)
    # Controlla la lista completa degli endpoint e che l'endpoint designato appartenga agli endpoint probabilistici calibrati.
    allowed_designated = {m+'_calibrated' for m in s['finalists']}|{'ridge_history_calibrated'}
    if not legacy:
        allowed_designated.add('ensemble_calibrated')
    require(s['endpoints']==expected_endpoints(list(s['finalists']), include_ensemble=not legacy) and
            s['designated_endpoint'] in allowed_designated,'Lista endpoint non conforme.')
    # Verifica che la cartella del freeze contenga esattamente tutti i file attesi con hash locali integri.
    files={'approval.json','campaign_summary.json','scaler.json','ridge.json','persistence_prob.json','split_manifest.json','experiment_plan.json'}
    files|={f'{m}.pt' for m in s['finalists']}
    require(set(s['artifacts'])==files, 'Artifact set della selezione incompleto.')
    check_local(path.parent,s['artifacts'])
    require(s['artifacts']['split_manifest.json']==s.get('manifest_sha256') and
            s['artifacts']['experiment_plan.json']==current['plan_sha256'], 'Manifest o plan congelato diverso.')
    if legacy:
        manifest = read_json(path.parent/'split_manifest.json')
        require(manifest.get('schema') in ('greenearthnet.experiment_split.v1', 'greenearthnet.experiment_split.v2')
                and 'fit' in manifest.get('partitions', {}), 'Manifest storico non riconosciuto.')
    # Facoltativamente verifica anche i file sorgente originali e, in v2, ricontrolla le copie congelate di approvazione e summary.
    if verify_sources:check_external(s['source_evidence'])
    if not legacy:_check_frozen_approval(path,s,current)
    return path,s


def read_selection(path, digest, *, current=None, verify_sources=True):
    """Gate operativo: esclusivamente freeze v2 e identita' corrente."""
    return _read_selection(path,digest,current=current,verify_sources=verify_sources)


def inspect_legacy_selection(path, digest):
    """Ispeziona le copie congelate, anche se le sorgenti originali non sono disponibili."""
    return _read_selection(path,digest,verify_sources=False,legacy=True)


def validate_calibration_record(derived, parent, parent_digest, selection_digest):
    """La calibrazione modifica solo i metadati/fattori, non i pesi o la ricetta."""
    # Verifica che il blocco `calibration` abbia schema, scala, quantili, supporto e riferimenti SHA-256 corretti.
    from src.modeling.calibration import SCHEME, NOMINAL
    from src.config import TARGET_NAMES, QUANTILES
    c=derived.get('calibration')
    require(isinstance(c,dict) and c.get('scheme')==SCHEME and c.get('nominal')==NOMINAL
            and c.get('scale')=='raw' and c.get('target_names')==list(TARGET_NAMES) and c.get('quantiles')==list(QUANTILES)
            and c.get('fit')==parent['provenance']['calibration_reserved']
            and len(c.get('n_valid',[]))==3 and all(type(n) is int and n>0 for n in c['n_valid'])
            and c.get('parent_sha256')==parent_digest and
            c.get('selection_freeze_sha256')==selection_digest,'Provenienza del calibratore non valida.')
    # Verifica l'identità bit-a-bit di tutti i metadati non-calibration e di tutti i tensori dei pesi rispetto al checkpoint parent.
    require(set(derived)==set(parent) and all(derived[k]==parent[k] for k in parent if k not in ('calibration','model')) and
            set(derived['model'])==set(parent['model']) and
            all(torch.equal(v,parent['model'][k]) for k,v in derived['model'].items()),'Il calibratore ha alterato il parent.')
    k=np.asarray(c.get('factors'),dtype=float)
    require(k.shape==(3,) and np.isfinite(k).all() and (k>=0).all(), 'Fattori non validi.')


def validate_ensemble_calibration_record(record, selection, manifest, selection_digest):
    """Valida metadati, membri, pesi, provenienza e fattori della calibrazione ensemble."""
    # Verifica la coerenza dei membri, dei pesi uniformi, degli hash dei checkpoint membri e della provenienza su `calibration`.
    from src.modeling.calibration import SCHEME as CAL_SCHEME, NOMINAL
    from src.modeling.ensemble import SCHEME as ENS_SCHEME, validate_weights
    from src.config import TARGET_NAMES, QUANTILES
    members = sorted(selection['finalists'])
    expected_weights = list(validate_weights(len(members)))
    expected_member_sha = {m: selection['artifacts'][f'{m}.pt'] for m in members}
    require(isinstance(record, dict)
            and record.get('scheme') == CAL_SCHEME
            and record.get('ensemble_scheme') == ENS_SCHEME
            and record.get('scale') == 'raw'
            and record.get('nominal') == NOMINAL
            and record.get('target_names') == list(TARGET_NAMES)
            and record.get('quantiles') == list(QUANTILES)
            and record.get('members') == members
            and record.get('weights') == expected_weights
            and record.get('member_sha256') == expected_member_sha
            and record.get('fit') == {'train_val': expected_provenance(manifest, 'calibration')}
            and record.get('selection_freeze_sha256') == selection_digest,
            'Metadati o provenienza della calibrazione ensemble non validi.')
    counts = record.get('n_valid')
    require(isinstance(counts, list) and len(counts) == len(TARGET_NAMES)
            and all(type(n) is int and n > 0 for n in counts),
            'Conteggi della calibrazione ensemble non validi.')
    factors = record.get('factors')
    require(isinstance(factors, list), 'Fattori della calibrazione ensemble mancanti.')
    k = np.asarray(factors, dtype=float)
    require(k.shape == (len(TARGET_NAMES),) and np.isfinite(k).all() and (k >= 0).all(),
            'Fattori della calibrazione ensemble non validi.')


def _read_final(path, digest, *, current=None, verify_sources=True, require_complete=True,
                legacy=False, legacy_selection_path=None):
    # Verifica un `final_freeze.json` (e la sua catena di legami fino a `selection_freeze.json`, `session.json` e tutti gli artefatti calibrati).
    path=external_file(path)
    require(len(digest)==64 and sha256(path)==digest,'SHA256 del freeze finale non coincide.')
    f=read_json(path)
    schema=LEGACY_FINAL_SCHEMA if legacy else FINAL_SCHEMA
    require(f.get('schema')==schema and f.get('debug') is False and f.get('scope')=='official_frozen'
            and f.get('splits')==list(OFFICIAL), 'Freeze finale non valido o legacy non operativo.')
    if not legacy:
        require(f.get('manifest_sha256')==MANIFEST_SHA256, 'Manifest finale diverso dal manifest corrente.')
    if legacy:
        require('metric_schema' not in f,'Schema storico ambiguo.')
        current=f['identity'] if current is None else current
    else:
        check_frozen_metric_identity(f)
        current=protocol_identity() if current is None else current
    check_identity(f['identity'],current)
    # Controlla lo stato della sessione di calibrazione (`completed` con hash finale oppure `running` durante la chiusura).
    if require_complete or not legacy:
        session=read_json(path.parent/'session.json')
        require(session.get('selection_sha256')==f.get('selection_sha256'),
                'Sessione calibration legata a una selezione diversa.')
        if legacy:
            require(session.get('schema')==LEGACY_CALIBRATION_SESSION_SCHEMA,
                    'Sessione calibration storica non conforme.')
        else:
            require(session.get('schema')==CALIBRATION_SESSION_SCHEMA,
                    'Schema sessione calibration non conforme.')
            check_frozen_metric_identity(session)
        if require_complete:
            require(session.get('status')=='completed' and session.get('final_sha256')==digest,
                    'Calibrazione non completata.')
        else:
            require(session.get('status')=='running', 'Sessione calibration non in corso.')
    # Verifica il `selection_freeze.json` padre e la coerenza con il marker `calibration_started.json`.
    source = legacy_selection_path if legacy and legacy_selection_path is not None else f['selection_path']
    sp,s=_read_selection(source,f['selection_sha256'],current=current,
                         verify_sources=verify_sources,legacy=legacy)
    require(f.get('manifest_sha256')==s['manifest_sha256'], 'Manifest diverso tra i due freeze.')
    if not legacy:
        require(all(f[k]==s[k] for k in ('metric_schema','conventions','wis_support_ratified')),
                'Convenzioni mutate tra i due freeze.')
    marker = sp.parent/'calibration_started.json'
    require(not marker.is_symlink(), 'Registro calibration tramite link.')
    if not legacy:
        require(f.get('calibration_started_sha256') == sha256(marker),
                'Registro calibration alterato.')
    lock=read_json(marker)
    if 'recovery_inputs' in lock:
        check_external(lock['recovery_inputs'])
    require(lock.get('selection_sha256')==f['selection_sha256'] and
            (legacy and bool(lock.get('calibration_dir')) or lock.get('calibration_dir')==str(path.parent)),
            'Tentativo calibration non autorizzato.')
    # Controlla che endpoint, endpoint designato, device, batch e insieme di file calibrati coincidano con quanto congelato.
    require(f['endpoints']==s['endpoints'] and f['designated_endpoint']==s['designated_endpoint']
            and f['device']==s['device'] and f['val_batch']==s['val_batch'],'Endpoint, device o batch modificati dopo freeze.')
    files={'ridge_calibration.json','calibration_metrics.csv','calibration_predictions.npz'}|{m+'_calibrated.pt' for m in s['finalists']}
    if not legacy:
        files.add('ensemble_calibration.json')
    require(set(f['artifacts'])==files,'Artifact set calibrato incompleto.')
    check_local(path.parent,f['artifacts'])
    if legacy:
        # Lo split storico ha ruoli diversi. L'ispezione si ferma alle copie e ai legami congelati.
        return path,f,sp,s
    # In v2 verifica singolarmente i checkpoint calibrati, la calibrazione ensemble, la banca Ridge e le tabelle metriche esportate.
    for m in s['finalists']:
        parent=torch.load(sp.parent/f'{m}.pt',map_location='cpu',weights_only=True)
        derived=torch.load(path.parent/f'{m}_calibrated.pt',map_location='cpu',weights_only=True)
        validate_calibration_record(derived,parent,s['artifacts'][m+'.pt'],f['selection_sha256'])
    manifest=load_manifest()
    ensemble_cal=read_json(path.parent/'ensemble_calibration.json')
    validate_ensemble_calibration_record(ensemble_cal,s,manifest,f['selection_sha256'])
    bank=read_json(path.parent/'ridge_calibration.json')
    require(bank.get('scheme')=='ridge_reserved_residual_quantiles_v1' and bank.get('parent_sha256')==s['artifacts']['ridge.json'] and bank.get('selection_freeze_sha256')==f['selection_sha256']
            and bank.get('fit')=={'train_val':expected_provenance(manifest,'calibration')},'Banca Ridge non coerente con reservation.')
    offsets=np.asarray(bank.get('offsets'),dtype=float)
    require(offsets.shape==(3,3,3) and np.isfinite(offsets).all() and (np.diff(offsets,axis=-1)>=0).all()
            and bank.get('quantiles')==[.1,.5,.9], 'Banca Ridge non valida.')
    verify_calibration_artifact(path.parent,sp.parent,s,bank,f['selection_sha256'],manifest,ensemble_cal=ensemble_cal)
    verify_calibration_metric_table(path.parent,s,manifest,bank,ensemble_cal=ensemble_cal)
    return path,f,sp,s


def read_final(path, digest, *, current=None, verify_sources=True, require_complete=True):
    """Gate operativo: entrambi i freeze v2 e identita' corrente."""
    return _read_final(path,digest,current=current,verify_sources=verify_sources,require_complete=require_complete)


def inspect_legacy_final(path, digest, *, selection_path=None):
    """Ispezione di impronte e legami storici, senza interpretare predizioni o pesi."""
    return _read_final(path,digest,verify_sources=False,legacy=True,legacy_selection_path=selection_path)


def verify_calibration_artifact(root,parent_root,selection,bank,digest,manifest,*,ensemble_cal=None):
    """Ricalcola fattori e banca dai soli residui di calibration esportati."""
    # Ricarica le predizioni congelate della partizione `calibration` e riproduce da zero tutti i parametri di calibrazione.
    from src.modeling.calibration import fit_interval_scale, scale_intervals
    from src.modeling.ensemble import combine_raw_predictions
    from src.evaluation.ridge import hash_ids
    if ensemble_cal is None:
        ensemble_cal = read_json(root/'ensemble_calibration.json')
    with np.load(root/'calibration_predictions.npz',allow_pickle=False) as z:
        roles=('calibration',)
        for role in roles:
            expected=manifest['partitions'][role]
            ids=z[role+'__ids']
            require(len(ids)==len(set(ids.tolist()))==expected['n_windows'] and hash_ids(ids)==expected['ids_sha256'],
                    'ID calibration diversi dal manifest.')
        joined=lambda key:np.concatenate([z[r+'__'+key] for r in roles])
        y,valid,last=joined('y'),joined('valid'),joined('last')
        require(((valid==0)|(valid==1)).all(),'Maschera calibration non binaria.')
        # 1) Ricalcola i fattori conformali di ciascun finalista neurale e verifica la corrispondenza degli intervalli calibrati.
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
        # 2) Ricostruisce le predizioni dell'ensemble, ne ricalcola i fattori conformali e verifica gli intervalli calibrati.
        members=sorted(selection['finalists'])
        ens_pred=joined('ensemble')
        expected_ens=combine_raw_predictions([joined(m) for m in members], ensemble_cal['weights'])
        require(np.allclose(ens_pred,expected_ens,rtol=1e-6,atol=1e-7),
                'Predizioni ensemble incoerenti con la media dei membri.')
        ens_factors,ens_counts=fit_interval_scale(dict(y_pred=ens_pred,y_true=y,target_valid=valid))
        require(ensemble_cal['factors']==ens_factors and ensemble_cal['n_valid']==ens_counts,
                'Fattori ensemble non riproducibili dalla calibration riservata.')
        ens_adjusted=joined('ensemble_calibrated')
        expected_ens_adj=scale_intervals(torch.as_tensor(ens_pred),ens_factors).numpy()
        require(np.array_equal(ens_pred[...,1],ens_adjusted[...,1]) and
                np.allclose(ens_adjusted,expected_ens_adj,rtol=1e-6,atol=1e-7),
                'Intervalli ensemble calibrati incoerenti.')
        # 3) Ricalcola la banca dei quantili residui Ridge e ne verifica l'uguaglianza esatta con `ridge_calibration.json`.
        point=joined('ridge_history_point')[...,1]
        recomputed=ridge_calibration_bank(dict(y=y,valid=valid,last=last),point,fit=bank['fit'],
                        parent_digest=sha256(parent_root/'ridge.json'),selection_digest=digest)
        require(recomputed==bank,'Banca Ridge non riproducibile dalla calibration riservata.')


def verify_calibration_metric_table(root, selection, manifest, bank, *, ensemble_cal=None):
    """Ricalcolo delle diagnostiche E.3.2 dal solo NPZ congelato, senza fit nuovo.

    Non usa le selection per ristimare fattori/offset o scegliere endpoint.
    I calibratori sono verificati separatamente in verify_calibration_artifact.
    """
    from io import StringIO
    import pandas as pd
    from src.evaluation.advanced_metrics import summarize
    from src.evaluation.ridge import hash_ids
    from src.modeling.calibration import scale_intervals
    from src.modeling.ensemble import combine_raw_predictions

    if ensemble_cal is None:
        ensemble_cal = read_json(root/'ensemble_calibration.json')
    members=sorted(selection['finalists'])
    factors={m:torch.load(root/(m+'_calibrated.pt'),map_location='cpu',weights_only=True)['calibration']['factors']
             for m in selection['finalists']}
    roles=('selection','calibration')
    names=[n for m in members for n in (m,m+'_calibrated')]
    names+=['ensemble','ensemble_calibrated']
    names+=['ridge_history_point','ridge_history_oof','ridge_history_calibrated']
    keys=('ids','y','valid','last','area','climate','days')
    rows=[]
    # Apre l'NPZ congelato, controlla l'insieme esatto degli array e verifica ID, aree e trasformazioni su `selection` e `calibration`.
    with np.load(root/'calibration_predictions.npz',allow_pickle=False) as z:
        require(set(z.files)=={r+'__'+k for r in roles for k in (*keys,*names)},
                'Contenuto NPZ calibration incompleto o inatteso.')
        seen=set()
        for role in roles:
            pop={k:z[role+'__'+k] for k in keys}
            expected=manifest['partitions'][role]
            ids=pop['ids'].tolist()
            require(len(ids)==len(set(ids))==expected['n_windows']
                    and hash_ids(ids)==expected['ids_sha256'] and not seen.intersection(ids),
                    'ID selection/calibration non appaiati o sovrapposti.')
            seen.update(ids)
            require(sorted(set(pop['area'].tolist()))==expected['areas'],
                    'Aree selection/calibration diverse dal manifest.')
            # Verifica la coerenza delle predizioni calibrate dei finalisti, dell'ensemble e di `ridge_history_calibrated`.
            for m,k in factors.items():
                raw=z[role+'__'+m];adj=z[role+'__'+m+'_calibrated']
                expected_adj=scale_intervals(torch.as_tensor(raw),k).numpy()
                require(np.array_equal(raw[...,1],adj[...,1])
                        and np.allclose(adj,expected_adj,rtol=1e-6,atol=1e-7),
                        'Intervalli calibrati incoerenti nella diagnostica.')
            ens_raw=z[role+'__ensemble'];ens_adj=z[role+'__ensemble_calibrated']
            expected_ens=combine_raw_predictions([z[role+'__'+m] for m in members], ensemble_cal['weights'])
            require(np.allclose(ens_raw,expected_ens,rtol=1e-6,atol=1e-7),
                    'Predizioni ensemble incoerenti nella diagnostica.')
            expected_ens_adj=scale_intervals(torch.as_tensor(ens_raw),ensemble_cal['factors']).numpy()
            require(np.array_equal(ens_raw[...,1],ens_adj[...,1])
                    and np.allclose(ens_adj,expected_ens_adj,rtol=1e-6,atol=1e-7),
                    'Intervalli ensemble calibrati incoerenti nella diagnostica.')
            point=z[role+'__ridge_history_point']
            require(point.shape==(*pop['y'].shape,3)
                    and np.array_equal(point[...,0],point[...,1])
                    and np.array_equal(point[...,1],point[...,2]),
                    'Formato point-only Ridge non conforme.')
            ridge_expected=np.where(np.isfinite(pop['last'][:,None,:,None]),
                                    point+np.asarray(bank['offsets']),point)
            require(np.allclose(z[role+'__ridge_history_calibrated'],ridge_expected,rtol=1e-10,atol=1e-12),
                    'Forecast Ridge calibrato incoerente con la banca.')
            # Ricalcola tutte le metriche stratificate E.3.2 per ogni endpoint e ruolo.
            for name in names:
                kind='point_only' if name in POINT_ONLY else 'probabilistic'
                summary,_=summarize(pop['y'],z[role+'__'+name],pop['valid'],pop['last'],
                                    pop['area'],pop['climate'],pop['days'],kind)
                common=dict(model=name,split=role,kind=kind,debug=False,metric_schema=METRIC_SCHEMA)
                rows.extend(dict(common,**r) for r in summary)
    # Normalizzare il round-trip CSV (NaN e colonne stringa) ma non i valori.
    # L'ordine delle colonne/righe non e' una metrica: confronto per chiave.
    key=['split','model','kind','level','group','sub_group']
    kwargs=dict(keep_default_na=False,na_values=[''],dtype={k:str for k in key})
    expected=pd.read_csv(StringIO(pd.DataFrame(rows).to_csv(index=False)),**kwargs)
    observed=pd.read_csv(root/'calibration_metrics.csv',**kwargs)
    require(set(observed.columns)==set(expected.columns) and not observed.duplicated(key).any(),
            'Schema o chiavi calibration_metrics.csv non conformi.')
    try:
        cols=sorted(expected.columns)
        pd.testing.assert_frame_equal(
            observed.sort_values(key)[cols].reset_index(drop=True),
            expected.sort_values(key)[cols].reset_index(drop=True),
            check_dtype=False, check_exact=False, rtol=1e-8, atol=1e-12)
    except AssertionError as exc:
        raise ValueError('Metriche calibration non riproducibili dal NPZ congelato.') from exc


def ridge_calibration_bank(data, point, *, fit, parent_digest, selection_digest):
    # Stima sulla partizione `calibration` i quantili empirici [0.1, 0.5, 0.9] dei residui Ridge per ciascuno dei 3 step x 3 indici VI.
    y=np.asarray(data['y'],dtype=np.float64); valid=np.asarray(data['valid'],dtype=bool)
    last=np.asarray(data['last'],dtype=np.float64); point=np.asarray(point,dtype=np.float64)
    require(y.shape==valid.shape==point.shape and y.shape[1:]==(3,3) and last.shape==(len(y),3)
            and np.isfinite(y[valid]).all() and np.isfinite(point).all(),'Array calibration Ridge non validi.')
    offsets=np.zeros((3,3,3)); counts=np.zeros((3,3),dtype=int)
    for h in range(3):
        for j in range(3):
            # Include solo le osservazioni con target valido e ancora di persistenza finita (coerente con CONVENTIONS).
            m=valid[:,h,j]&np.isfinite(last[:,j]); require(m.any(),'Residui calibration assenti.')
            offsets[h,j]=np.quantile(y[m,h,j]-point[m,h,j],[.1,.5,.9]); counts[h,j]=m.sum()
    return dict(quantiles=[.1,.5,.9],offsets=offsets.tolist(),counts=counts.tolist(),fit=fit,
                parent_sha256=parent_digest,selection_freeze_sha256=selection_digest,
                scheme='ridge_reserved_residual_quantiles_v1')