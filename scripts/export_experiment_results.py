"""Export modality-specific views of archived joint experiments without model fitting."""
from pathlib import Path
import argparse,json,hashlib
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]

def export(out):
    source=ROOT/'experiments'
    single=source/'fusion/single'
    bio=out/'bio/single/gene978';bio.mkdir(parents=True,exist_ok=True)
    for name in ('macro_metrics.tsv','endpoint_metrics.tsv','tuning_trials.tsv','resources.tsv','MLP_seed_scores.tsv'):
        frame=pd.read_table(single/name)
        selected=frame[frame.model.str.startswith('Bio_')]
        assert len(selected)>0,name
        selected.to_csv(bio/name,sep='\t',index=False)
    with np.load(single/'predictions_locked.npz') as z:
        keys=['ids','tasks','train','valid','test']
        np.savez_compressed(bio/'predictions.npz',**{k:z[k] for k in z.files if k in keys or k.startswith('Bio_')})
        dest=out/'fusion/single';dest.mkdir(parents=True,exist_ok=True)
        np.savez_compressed(dest/'model_predictions.npz',**{k:z[k] for k in z.files if k in keys or '_Early_' in k or '_Residual_' in k or '_Late_' in k})
    selected=json.loads((single/'selection_lock.json').read_text())['selected']
    (bio/'selected_settings.json').write_text(json.dumps({k:v for k,v in selected.items() if k.startswith('Bio_')},indent=2)+'\n')
    joint=source/'fusion/oof'
    with np.load(joint/'oof_predictions.npz') as z:
        for domain,model in [('chemical','Chem'),('bio','Bio_L2'),('fusion','Late_L2')]:
            dest=out/domain/'oof';dest.mkdir(parents=True,exist_ok=True)
            np.savez_compressed(dest/'predictions.npz',**{k:z[k] for k in ('ids','tasks','y','fold',model)})
            for name,index in [('macro_metrics.tsv','scope'),('endpoint_metrics.tsv','assay')]:
                frame=pd.read_table(joint/name)
                frame[[index,model]].to_csv(dest/(name if domain != 'fusion' else 'late_fusion_'+name),sep='\t',index=False)
    sources=['fusion/single/predictions_locked.npz','fusion/single/selection_lock.json','fusion/oof/oof_predictions.npz','fusion/oof/macro_metrics.tsv','fusion/oof/endpoint_metrics.tsv']
    (out/'export_sources.json').write_text(json.dumps({name:hashlib.sha256((source/name).read_bytes()).hexdigest() for name in sources},indent=2)+'\n')
    print('Exported Bio-only single results and modality-specific OOF predictions.')

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,default=ROOT/'work/experiment_exports')
    args=parser.parse_args()
    export(args.out)
