from __future__ import annotations

import argparse
import os
from pathlib import Path

if __name__ == '__main__':
    os.environ['PYTORCH_ENABLE_MPS_FALLBACK'] = '0'

from src.protocol.campaign import STAGES, execute
# Re-export: usati tramite l'alias src.core.run_campaign.
from src.protocol.campaign import verify_completed_campaign, verify_neural_forward  # noqa: F401


def main(argv=None):
    """Avvia la campagna nella modalita' richiesta."""
    os.environ['PYTORCH_ENABLE_MPS_FALLBACK']='0'
    ap=argparse.ArgumentParser(description=__doc__,allow_abbrev=False);sub=ap.add_subparsers(dest='mode',required=True)
    sub.add_parser('plan',allow_abbrev=False)
    for mode in ('init','run','status','verify','complete-summary','approval-template','wis-template','register-wis'):
        a=sub.add_parser(mode,allow_abbrev=False);a.add_argument('--run-dir',type=Path,required=True)
        if mode=='init':
            a.add_argument('--scaler-path',type=Path,required=True);a.add_argument('--device',choices=('cpu','mps','cuda'),required=True)
            a.add_argument('--batch',type=int,required=True);a.add_argument('--smoke',action='store_true')
        if mode=='run':
            a.add_argument('--stage',choices=STAGES,required=True);a.add_argument('--execute-scientific',action='store_true');a.add_argument('--retry-reason')
        if mode in ('approval-template','wis-template'):a.add_argument('--out',type=Path,required=True)
        if mode=='register-wis':a.add_argument('--ratification',type=Path,required=True)
        if mode=='verify':
            a.add_argument('--replay-neural',action='store_true',
                           help='Ricarica i checkpoint e confronta il forward sulla selection già autorizzata.')
    a=ap.parse_args(argv)
    execute(a)


if __name__ == '__main__':
    main()
