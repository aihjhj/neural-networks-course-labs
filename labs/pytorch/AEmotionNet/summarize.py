"""Check labels and saved predictions without PyTorch or the original WAV files."""
import csv
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2] / 'results' / 'task6_audio_cnn'
NEW = ROOT / 'retrained'
OLD = ROOT / 'reference'
SEEDS = [1234,2025,3407]


def read(path):
    with path.open(encoding='utf-8-sig') as fp:
        return list(csv.DictReader(fp))


def predictions(path):
    rows = read(path)
    keys = [r['clip_id'].replace(chr(92),'/') for r in rows]
    assert len(keys)==len(set(keys))
    arr = np.array([[float(r[k]) for k in ['gt_valence','gt_arousal','pred_valence','pred_arousal']] for r in rows])
    assert np.isfinite(arr).all()
    return keys,arr[:,:2],arr[:,2:]


def export(path,cols,rows):
    with path.open('w',newline='',encoding='utf8') as fp:
        w = csv.writer(fp)
        w.writerow(cols)
        w.writerows(rows)


def metrics(y,p):
    cov = ((y-y.mean(0))*(p-p.mean(0))).mean(0)
    c = 2*cov / (y.var(0)+p.var(0)+(y.mean(0)-p.mean(0))**2)
    mse = ((y-p)**2).mean(0)
    return [mse.mean(),*c,c.mean(),*np.sqrt(mse),*np.abs(y-p).mean(0)]


def summarize():
    summary,groups = [], []
    train_keys,yt,_ = predictions(OLD/'train_replay.csv')
    source = lambda k:k.split('/')[0].split('_')[0]
    train_sources = set(map(source,train_keys))
    for part,count in [('train',1954),('validation',226)]:
        keys,y,ref = predictions(OLD/('train_replay.csv' if part=='train' else 'valid_replay.csv'))
        assert len(keys)==count
        if part=='validation':
            assert not set(keys).intersection(train_keys)
            k,t,v = predictions(OLD/'original.csv')
            assert k==keys
            np.testing.assert_allclose(t,y,atol=1e-6,rtol=0)
            np.testing.assert_allclose(v,ref,atol=1e-5,rtol=0)
            print('Maximum absolute difference for original checkpoint:',abs(v-ref).max())
        models = {'baseline':np.broadcast_to(yt.mean(0),y.shape),'STPNet':ref}
        for variant in ('drop50','uniform_sources'):
            directory = ROOT/'sensitivity'/variant
            runs = []
            for seed in SEEDS:
                k,t,p = predictions(directory/f'mean_var_{seed}'/(part+'.csv'))
                assert k==keys
                np.testing.assert_allclose(t,y,atol=1e-6,rtol=0)
                runs.append(p)
            models[variant] = np.mean(runs,axis=0)
            export(directory/f'mean_var_{part}.csv',
                   ['clip_id','gt_valence','gt_arousal','pred_valence','pred_arousal'],
                   ([key,*a,*b] for key,a,b in zip(keys,y,models[variant])))
        for mode in ['mean','mean_var']:
            folders = [NEW/f'{mode}_{seed}' for seed in SEEDS]
            if not all((d/(part+'.csv')).exists() for d in folders):
                if mode=='mean':
                    continue
                raise FileNotFoundError('Run training for all three seeds first')
            runs = []
            for d in folders:
                k,t,p = predictions(d/(part+'.csv'))
                assert keys==k
                np.testing.assert_allclose(t,y,atol=1e-6,rtol=0)
                hist = read(d/'history.csv')
                row = min(hist,key=lambda r:float(r['criterion']))
                vals = metrics(y,p)
                prefix = 'val_' if part=='validation' else 'train_'
                np.testing.assert_allclose(vals[:6],[float(row[prefix+a]) for a in
                       ['mse','ccc_v','ccc_a','ccc','rmse_v','rmse_a']],atol=1e-6,rtol=0)
                summary.append([part,d.name,count,int(row['epoch']),len(hist),*vals])
                runs.append(p)
            models[mode] = np.mean(runs,axis=0)
            export(NEW/f'{mode}_{part}.csv',
                   ['clip_id','gt_valence','gt_arousal','pred_valence','pred_arousal'],
                   ([key,*a,*b] for key,a,b in zip(keys,y,models[mode])))
        for name,p in models.items():
            vals = metrics(y,p)
            summary.append([part,name,count,'','',*vals])
            print(part,name,' '.join(f'{a:.6f}' for a in vals))
            if part=='validation':
                shared = np.array([source(k) in train_sources for k in keys])
                for split,idx in [('shared',shared),('unseen',~shared)]:
                    groups.append([split,name,idx.sum(),len(set(map(source,np.array(keys)[idx]))),
                                   *metrics(y[idx],p[idx])])
    fields = ['mse','ccc_v','ccc_a','ccc','rmse_v','rmse_a','mae_v','mae_a']
    export(ROOT/'metrics.csv',['split','model','clips','selected','last',*fields],summary)
    export(ROOT/'sources.csv',['subset','model','clips','sources',*fields],groups)


if __name__=='__main__':
    summarize()
    from shutil import copy2
    req = ROOT.parent/'required/task6'
    req.mkdir(parents=True,exist_ok=True)
    copy2(ROOT/'metrics.csv',req/'task6_summary.csv')
    copy2(NEW/'mean_var_validation.csv',req/'validation_predictions.csv')
