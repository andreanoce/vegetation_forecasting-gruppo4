"""A.5.2.8: manifest congelato, solo metadati JSON del train ufficiale.
Usa le date finali JSON, gia' verificate in A.5.2.1 contro i timestamp NPZ.
Non apre array, target, ID/OOD o future_noise. Nessuna modifica al repo.
"""
from __future__ import annotations
import argparse, csv, hashlib, itertools, json, math, zipfile
from collections import Counter, defaultdict
from pathlib import Path

FOLDER = 'train_multi_output_clear_sky'
HOLD = {'29TPH','30TYR','31TDH','32TNR','32VMM','32VPP','34TDQ','34TEL'}
PROTECT = {'BSk','Cfb','Csa','Dfb'}
EXPECTED = {'fit':81476,'val_s':4209,'val_t':12504,'excluded':6510}
ASSIGN_HASH = '19a4e374a7e433666b29fa06ef5647e3cf6fb94e63d06588c26bf9f157ecfd2d'
FIT_HASH = 'a42b45ceea9f9b8f584f59926e42d0cdd6e50f8c3eb67b2d22d99c99b636c320'

def check(ok, msg):
    if not ok:
        raise ValueError(msg)

def metadata(data):
    if data.is_file():
        with zipfile.ZipFile(data) as z:
            prefix = f'PROJECT/DATA/{FOLDER}/'
            names = sorted(n for n in z.namelist() if n.startswith(prefix) and n.endswith('.json') and n[:-5]+'.npz' in z.namelist())
            for name in names:
                yield Path(name).stem, json.loads(z.read(name))
    else:
        root = data if data.name == FOLDER else data/FOLDER
        for path in sorted(root.glob('*.npz')):
            yield path.stem, json.loads(path.with_suffix('.json').read_text(encoding='utf-8'))

def rows(data):
    result=[]
    assignment=hashlib.sha256(); fit=hashlib.sha256(); meta_hash=hashlib.sha256()
    for area, meta in metadata(data):
        check(str(meta['area']) == area, f'Area errata: {area}')
        for i,r in enumerate(meta['metadata_records']):
            h,e = str(r['history_start'])[:10],str(r['future_end'])[:10]
            check(str(r['area'])==area and h<e, f'Metadati errati: {area}:{i}')
            part='val_s' if area in HOLD else 'fit' if e<'2019-07-01' else 'val_t' if h>='2019-07-08' else 'excluded'
            pos=f'{area}.npz:{i}'
            row={'part':part,'area':area,'climate':str(r['climate']),'pos':pos,'csv':str(r['csv']),'start':h,'origin':str(r['history_end'])[:10],'first_target':str(r['future_start'])[:10],'end':e}
            assignment.update(f'{pos}:{part}\n'.encode())
            if part=='fit': fit.update(f'{pos}:fit\n'.encode())
            meta_hash.update((json.dumps(row,sort_keys=True,separators=(',',':'))+'\n').encode())
            result.append(row)
    check(dict(Counter(r['part'] for r in result))==EXPECTED,'Numerosita Foundation non coincidenti')
    check(assignment.hexdigest()==ASSIGN_HASH,'Assegnazioni Foundation non coincidenti')
    check(fit.hexdigest()==FIT_HASH,'Fit Foundation non coincidente')
    check(len({r['pos'] for r in result})==len(result),'ID duplicati')
    return result, meta_hash.hexdigest()

def grouped(rows, part):
    a=defaultdict(Counter)
    for r in rows:
        if r['part']==part: a[r['area']][r['climate']]+=1
    check(all(len(x)==1 for x in a.values()), f'{part}: clima non costante per area')
    return {area:(next(iter(c)),sum(c.values())) for area,c in sorted(a.items())}

def spatial_reserve(a):
    # Riserva esattamente 2 aree; conserva le 4 classi supportate dalla EDA.
    candidates=[area for area,(c,_) in a.items() if c not in PROTECT]
    n=math.ceil(len(a)/4); total=sum(x[1] for x in a.values())
    # minimizza |4*cal_windows - total|; tie-break lessicografico
    chosen=min(itertools.combinations(candidates,n),key=lambda x:(abs(4*sum(a[k][1] for k in x)-total),x))
    return list(chosen)

def temporal_reserve(a):
    groups=defaultdict(list)
    for area,(c,n) in a.items(): groups[c].append((area,n))
    # Classi con una sola area restano nella selection. Quota di 16 aree.
    eligible={c:v for c,v in sorted(groups.items()) if len(v)>=2}
    target=math.ceil(len(a)/4); n_eligible=sum(map(len,eligible.values()))
    quotas={c:1 for c in eligible}
    check(len(quotas)<=target<=sum(len(v)-1 for v in eligible.values()),'Quote non fattibili')
    while sum(quotas.values())<target:
        c=min((c for c in eligible if quotas[c]<len(eligible[c])-1),key=lambda c:(-(target*len(eligible[c])-quotas[c]*n_eligible),c))
        quotas[c]+=1
    chosen=[]
    for c,group in eligible.items():
        target_windows=sum(n for _,n in group); k=quotas[c]
        # Combinazioni limitate al singolo clima, massima 19 aree nello snapshot.
        best=min(itertools.combinations(group,k),key=lambda x:(abs(4*sum(n for _,n in x)-target_windows),tuple(area for area,_ in x)))
        chosen.extend(area for area,_ in best)
    return sorted(chosen),quotas

def describe(rs):
    ids=[f'{FOLDER}/{r["pos"]}' for r in rs]
    return {'areas':sorted({r['area'] for r in rs}),'n_windows':len(rs),'n_csv_groups':len({(r['area'],r['csv']) for r in rs}),'ids_sha256':hashlib.sha256(''.join(i+'\n' for i in ids).encode()).hexdigest(),'climate_windows':dict(sorted(Counter(r['climate'] for r in rs).items())),'climate_areas':{c:len({r['area'] for r in rs if r['climate']==c}) for c in sorted({r['climate'] for r in rs})}}

def build(data):
    rs, metadata_sha = rows(data)
    a_s=grouped(rs,'val_s'); a_t=grouped(rs,'val_t')
    cal_s=spatial_reserve(a_s); cal_t,quotas=temporal_reserve(a_t)
    parts={k:[] for k in ('fit','excluded','selection_s','selection_t','calibration_s','calibration_t')}
    for r in rs:
        p=r['part']
        role=p if p in ('fit','excluded') else ('calibration' if r['area'] in (cal_s if p=='val_s' else cal_t) else 'selection')+'_'+p[-1]
        parts[role].append(r)
    d={k:describe(v) for k,v in parts.items()}
    for s in ('s','t'):
        check(not(set(d[f'selection_{s}']['areas']) & set(d[f'calibration_{s}']['areas'])),f'Area condivisa {s}')
        check(d[f'selection_{s}']['n_windows']+d[f'calibration_{s}']['n_windows']==EXPECTED[f'val_{s}'],f'Conteggi {s}')
        for c in ('Csa','Dfb'):
            check(d[f'selection_{s}']['climate_windows'].get(c,0)>0,f'Selection {s}: {c} assente')
    check(not(set(d['fit']['areas']) & set(d['selection_s']['areas']+d['calibration_s']['areas'])),'Aree fit/spatial condivise')
    check(max(r['end'] for r in parts['fit'])<min(r['start'] for r in parts['selection_t']+parts['calibration_t']),'Overlap cronologico')
    check(set(cal_s)==set(d['calibration_s']['areas']) and set(cal_t)==set(d['calibration_t']['areas']),'Aree riservate non coincidenti')
    manifest={'schema':'greenearthnet.experiment_split.v1','status':'proposed_frozen_protocol_pending_group_review','foundation_commit':'a6bb67b8a74b757e3d70bc18b24f5b5768e0434b','data_assignment_sha256':ASSIGN_HASH,'scaler_fit_id_sha256':FIT_HASH,'metadata_sha256':metadata_sha,'split_policy':{'train_cutoff_date':'2019-07-01','val_start_date':'2019-07-08','spatial_val_areas':[a+'.npz' for a in sorted(HOLD)]},'reservation':{'fraction_areas':0.25,'seed':None,'spatial_protected_climates':sorted(PROTECT),'temporal_quotas':quotas,'selection_rule':'A.5.2.8 metadata only; fixed area lists, no model seed'},'partitions':d,'notes':['IDs ordered as Foundation flat train root/relative filename:row, newline delimited UTF-8.','Temporal areas can also occur in historical fit by design.','Spatial calibration cannot cover the priority climates: only one spatial area per class.','Metadata hashes do not certify numerical array contents.']}
    return manifest

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--data',required=True,type=Path);p.add_argument('--out',type=Path);p.add_argument('--verify',type=Path);args=p.parse_args()
    if bool(args.out)==bool(args.verify):p.error('Indicare uno solo fra --out e --verify')
    m=build(args.data)
    if args.verify:
        check(json.loads(args.verify.read_text())==m,'Manifest non riprodotto esattamente');print('OK: manifest identico; hash, aree, conteggi, supporto e cutoff verificati')
    else:
        with args.out.open('x',encoding='utf-8') as f:json.dump(m,f,indent=2,sort_keys=True);f.write('\n')
    for p,r in m['partitions'].items():print(p,r['n_windows'],len(r['areas']),r['n_csv_groups'],r['ids_sha256'][:12],r['climate_windows'])
    print('Calibration S:',m['partitions']['calibration_s']['areas']);print('Calibration T:',m['partitions']['calibration_t']['areas']);print('Quote T:',m['reservation']['temporal_quotas'])

if __name__=='__main__':main()
