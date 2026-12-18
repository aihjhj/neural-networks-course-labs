"""Check masked statistics and reproduce train/validation predictions from weights."""
import csv
import json

import numpy as np
import torch
from network import StatisticalPooling
from main import load_model, evaluate, scores, N


def verify(data,out,cfg,save=False):
    if not __debug__:
        raise RuntimeError("Run without -O to verify the saved predictions.")
    torch.set_num_threads(2)
    pool = StatisticalPooling('mean_var')
    v = torch.tensor([[[1.,2.],[3.,2.],[42.,17.]]],requires_grad=True)
    mask = torch.tensor([[[True],[True],[False]]])
    z = pool(v,mask)
    assert z.tolist()==[[2.,2.,1.,0.]]
    z.sum().backward()
    assert torch.equal(v.grad[0,2],torch.zeros(2))
    ids,y,_,_,stats = data
    report = {}
    for folder in sorted(out.glob('mean*_*')):
        if not (folder/'best.pt').exists():
            continue
        model,ck = load_model(folder/'best.pt')
        assert folder.name == f"{ck['mode']}_{ck['seed']}", folder.name
        assert ck['channels'] == cfg['channels'], folder.name
        for k,value in stats.items():
            torch.testing.assert_close(value,ck['stats'][k],atol=1e-5,rtol=1e-5)
        with (folder/'history.csv').open() as fp:
            history = list(csv.DictReader(fp))
        row = min(history,key=lambda r:float(r['criterion']))
        assert int(row['epoch']) == ck['epoch']
        for r in history:
            assert abs(float(r['val_mse'])-cfg['selection_weight']*float(r['val_ccc'])-float(r['criterion']))<1e-7
        p = evaluate(model,data,torch.arange(len(ids)))
        for part,sl,prefix in [('train',slice(N),'train_'),('validation',slice(N,None),'val_')]:
            with (folder/(part+'.csv')).open() as fp:
                saved = list(csv.DictReader(fp))
            assert [r['clip_id'] for r in saved]==list(ids[sl])
            array = np.array([[float(r[k]) for k in ('gt_valence','gt_arousal','pred_valence','pred_arousal')] for r in saved])
            np.testing.assert_allclose(array,np.c_[y[sl].numpy(),p[sl].numpy()],atol=1e-5,rtol=0)
            fields = ['mse','ccc_v','ccc_a','ccc','rmse_v','rmse_a']
            np.testing.assert_allclose(scores(y[sl],p[sl]),[float(row[prefix+k]) for k in fields],atol=1e-5,rtol=0)
        delta = max(float((evaluate(model,data,torch.arange(N,len(ids)),n)-p[N:]).abs().max())
                    for n in [1,8])
        assert delta<1e-5
        with torch.no_grad():
            x = torch.randn(4,33,16)
            lengths = torch.tensor([1,15,16,17])
            b = model(x,lengths)
            for i,k in enumerate(lengths):
                torch.testing.assert_close(b[i],model(x[i:i+1,:k],lengths[i:i+1])[0],atol=1e-5,rtol=0)
        report[folder.name] = dict(params=sum(t.numel() for t in model.parameters()),
                                    epoch=ck['epoch'],max_prediction_difference=delta,
                                    train=N,validation=len(ids)-N)
        print(folder.name,report[folder.name],flush=True)
    assert all(f'mean_var_{s}' in report for s in cfg['seeds'])
    if save:
        (out/'verification.json').write_text(json.dumps(report,indent=2),encoding='utf8')
    return report

