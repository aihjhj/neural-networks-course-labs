"""Replay the CPU CNNs without modifying any files and check the reported scores."""
import sys
import contextlib
import json
import numpy as np
import torch
import yaml
from main import HERE, data_from, N
from verify import verify
from summarize import ROOT, NEW, OLD, SEEDS, read, predictions, metrics


def check():
    if not __debug__:
        raise ValueError('Use normal Python mode so verification assertions are active.')
    cfg = yaml.safe_load((HERE/'config.yml').read_text(encoding='utf8'))
    torch.set_num_threads(cfg['threads'])
    data = data_from(HERE/cfg['cache'])
    ids,y,_,_,_ = data
    assert cfg['seeds']==SEEDS and cfg['source_power']==.5
    assert (HERE/cfg['output']).resolve()==NEW.resolve()
    req = ROOT.parent/'required/task6'
    assert (req/'task6_summary.csv').read_bytes()==(ROOT/'metrics.csv').read_bytes()
    assert (req/'validation_predictions.csv').read_bytes()==(NEW/'mean_var_validation.csv').read_bytes()
    scores = {(r['split'],r['model']):r for r in read(ROOT/'metrics.csv')}
    checks = {}
    for variant,directory in [('main',NEW),('drop50',ROOT/'sensitivity/drop50'),
                              ('uniform_sources',ROOT/'sensitivity/uniform_sources')]:
        with contextlib.redirect_stdout(sys.stderr):
            checks[variant] = verify(data,directory,cfg,save=False)
        saved = json.loads((directory/'verification.json').read_text(encoding='utf8'))
        modes = ['mean','mean_var'] if variant=='main' else ['mean_var']
        for mode in modes:
            for seed in SEEDS:
                key = f'{mode}_{seed}'
                actual = checks[variant][key]
                assert saved[key]['epoch']==actual['epoch']
                assert actual['params']==saved[key]['params']==(2722 if mode=='mean_var' else 2690)
                rows = read(directory/key/'history.csv')
                anchor,wait = float('inf'),0
                for i,row in enumerate(rows,1):
                    assert i==int(row['epoch']) and wait<cfg['patience']
                    assert all(np.isfinite(float(z)) for z in row.values())
                    j = float(row['criterion'])
                    if j<anchor-cfg['min_delta']:
                        anchor,wait = j,0
                    else:
                        wait += 1
                assert len(rows)==cfg['epochs'] or (len(rows)<cfg['epochs'] and wait==cfg['patience'])
                if variant=='main':
                    rec = scores['validation',key]
                    assert int(rec['selected'])==actual['epoch'] and int(rec['last'])==len(rows)
            for split in ('train','validation'):
                ps = [predictions(directory/f'{mode}_{s}'/(split+'.csv'))[2] for s in SEEDS]
                ensemble = predictions(directory/f'{mode}_{split}.csv')[2]
                np.testing.assert_allclose(ensemble,np.mean(ps,axis=0),atol=1e-6,rtol=0)
    cols=['mse','ccc_v','ccc_a','ccc','rmse_v','rmse_a','mae_v','mae_a']
    def compare(rec,target,pred):
        assert len(target)==int(rec['clips'])
        np.testing.assert_allclose(metrics(target,pred),[float(rec[k]) for k in cols],rtol=0,atol=1e-6)
    source=lambda k:k.split('/')[0].split('_')[0]
    seen=set(map(source,ids[:N]))
    shared=np.array([source(k) in seen for k in ids[N:]])
    assert len(seen)==110 and shared.sum()==125
    details={(r['subset'],r['model']):r for r in read(ROOT/'sources.csv')}
    for part,sl in [('train',slice(N)),('validation',slice(N,None))]:
        target = y[sl].numpy()
        paths = {'STPNet':OLD/('train_replay.csv' if part=='train' else 'valid_replay.csv'),
                 'mean_var':NEW/f'mean_var_{part}.csv','mean':NEW/f'mean_{part}.csv'}
        for variant in ('drop50','uniform_sources'):
            paths[variant]=ROOT/'sensitivity'/variant/f'mean_var_{part}.csv'
        for model in [*paths,'baseline']:
            if model=='baseline':
                pred=np.broadcast_to(y[:N].double().mean(0).numpy(),target.shape)
            else:
                keys,t,pred=predictions(paths[model])
                assert keys==list(ids[sl])
                np.testing.assert_allclose(t,target,rtol=0,atol=1e-6)
            compare(scores[part,model],target,pred)
            if part=='validation':
                for subset,mask in [('shared',shared),('unseen',~shared)]:
                    compare(details[subset,model],target[mask],pred[mask])
    row=scores['validation','mean_var']
    return dict(model='AudioCNN',train_clips=N,validation_clips=len(ids)-N,
                runs=checks,mean_ccc=float(row['ccc']),mse=float(row['mse']),
                generalization_gap=float(row['mse'])-float(scores['train','mean_var']['mse']))


if __name__=='__main__':
    print(json.dumps(check()))
