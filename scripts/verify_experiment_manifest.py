"""P.5.1: verifica il manifest sul Dataset reale, senza training o forward."""
from __future__ import annotations
import argparse
import gc
import json
from pathlib import Path
from Modelli.experiment_manifest import (load_manifest, verify_metadata_snapshot, check_partition,
    split_fixed_validation, MANIFEST_SHA256, SUBSET_SEED)
from Modelli.advanced_protocol import sample_subset, provenance_with_areas
from src.Eval.contracts import dataset_provenance
from src.Prep.dataset import GreenEarthNetDataset
from src.Prep.scaler import ArcsinhScaler


def main():
    p=argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    p.add_argument('--scaler-path',type=Path,required=True)
    p.add_argument('--pilot-limit',type=int,default=128)
    args=p.parse_args()
    if args.pilot_limit<1:p.error('pilot-limit positivo.')
    manifest=load_manifest();verify_metadata_snapshot(manifest)
    scaler=ArcsinhScaler.from_json(args.scaler_path)
    roles={}; debug={}
    for split in ('train','train_val_s','train_val_t'):
        full=GreenEarthNetDataset(split=split,scaler=scaler,climate_dropout_prob=0,weather_dropout_prob=0)
        if split=='train':
            subsets={'fit':full}
        else:
            side=split[-1];sel,cal=split_fixed_validation(full,manifest)
            subsets={f'selection_{side}':sel,f'calibration_{side}':cal}
            del sel,cal
        for role,ds in subsets.items():
            info=check_partition(ds,manifest,role);roles[role]=info
            limit=args.pilot_limit if role=='fit' else max(1,args.pilot_limit//4)
            sample=sample_subset(ds,limit,SUBSET_SEED)
            debug[role]=provenance_with_areas(sample)
            print(role,info['n_windows'],info['ids_sha256'],len(sample),debug[role]['ids_sha256'],flush=True)
            del sample
        del ds,subsets,full;gc.collect()
    print(json.dumps({'manifest_sha256':MANIFEST_SHA256,'subset_seed':SUBSET_SEED,
                      'full_roles':roles,'pilot_roles':debug},indent=2,allow_nan=False))
    print('OK: Dataset reale, partizioni fisse e subset pilot verificati; nessun forward.')


if __name__=='__main__':main()
