"""Train or evaluate CPU models. Paths in the YAML are relative to that file."""
import argparse
import os
for name in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[name] = '1'
import csv
import copy
from collections import Counter
from pathlib import Path
import yaml
import numpy as np
import torch
from torch.nn.utils.rnn import pad_sequence
from network import AudioCNN

HERE = Path(__file__).resolve().parent
N = 1954


def ccc(y,p):
    yc, pc = y-y.mean(0), p-p.mean(0)
    return (2*(yc*pc).mean(0) /
            (yc.square().mean(0)+pc.square().mean(0)+(y.mean(0)-p.mean(0)).square()+1e-8))


def scores(y,p):
    mse = (y-p).square().mean(0)
    v,a = ccc(y.double(),p.double()).tolist()
    return [float(mse.mean()),v,a,(v+a)/2,*mse.sqrt().tolist()]


def features(x,stats):
    z = ((x-stats['xm'])/stats['xs']).clamp(-4,4)
    mel = z[:,:40].reshape(-1,8,5).mean(-1)
    mel = mel - mel.mean(0)
    duration = ((torch.tensor(float(len(z))).log()-stats['lm'])/stats['ls']).clamp(-2,2)
    delta = torch.diff(mel,dim=0,prepend=mel[:1,:]).abs()
    flux = delta.mean(1,keepdim=True)
    jump = torch.diff(z[:,40:41],dim=0,prepend=z[:1,40:41]).abs()
    # Per-frame spectral contrast, less sensitive to broadband gain.
    contrast = mel - mel.mean(1,keepdim=True)
    return torch.cat((contrast, z[:,40:],duration.expand(len(z),1),
                      2*flux,2*jump),1)


def data_from(path):
    with np.load(path,allow_pickle=False) as data:
        ids, y = data['ids'], torch.tensor(data['y'],dtype=torch.float32)
        lengths, x = torch.from_numpy(data['lengths']), torch.from_numpy(data['x'])
    if (len(set(ids))!=2180 or len(ids)!=2180 or y.shape!=(2180,2)
            or lengths.shape!=(2180,) or x.shape!=(int(lengths.sum()),45)
            or not torch.isfinite(x).all() or not torch.isfinite(y).all()):
        raise ValueError('Invalid dataset')
    xt = x[:lengths[:N].sum()]
    stats = dict(xm=xt.mean(0), xs=xt.std(0).clamp_min(.05),
                 ym=y[:N].mean(0), ys=y[:N].std(0))
    log_l = lengths[:N].float().log()
    stats.update(lm=log_l.mean(),ls=log_l.std())
    seq = [features(v,stats) for v in torch.split(x, lengths.tolist())]
    return ids,y,lengths,seq,stats


def batch(data,idx):
    lengths,seq = data[2:4]
    x = pad_sequence([seq[i] for i in idx.tolist()],batch_first=True)
    return x,lengths[idx]


@torch.no_grad()
def evaluate(model,data,idx,size=64):
    model.eval()
    stats = data[-1]
    order = data[2][idx].argsort()
    pred = torch.cat([model(*batch(data,k)) for k in idx[order].split(size)])
    return pred[order.argsort()]*stats['ys']+stats['ym']


def save_predictions(path,ids,y,p):
    with path.open('w',encoding='utf-8',newline='') as f:
        w = csv.writer(f)
        w.writerow(['clip_id','gt_valence','gt_arousal','pred_valence','pred_arousal'])
        for key,a,b in zip(ids,y.tolist(),p.tolist()):
            w.writerow([key,*a,*b])


def fit(cfg,data,folder,mode,seed):
    folder.mkdir(parents=True,exist_ok=True)
    torch.manual_seed(seed)
    rng = torch.Generator().manual_seed(seed)
    ids,y,_,_,stats = data
    src = [key.split('/')[0].split('_')[0] for key in ids[:N]]
    counts = Counter(src)
    weights = torch.tensor([counts[key]**(-cfg['source_power']) for key in src])
    z = (y-stats['ym'])/stats['ys']
    net = AudioCNN(mode,cfg['channels'],cfg['dropout'])
    avg = copy.deepcopy(net).eval().requires_grad_(False)
    optimizer = torch.optim.AdamW(net.parameters(),lr=cfg['lr'],weight_decay=cfg['weight_decay'])
    best, anchor, wait = float('inf'), float('inf'), 0
    cols = ('mse','ccc_v','ccc_a','ccc','rmse_v','rmse_a')
    with (folder/'history.csv').open('w',newline='') as fp:
        log = csv.writer(fp)
        log.writerow(['epoch','objective']+[s+k for s in ('train_','val_') for k in cols]+['criterion'])
        for epoch in range(1,cfg['epochs']+1):
            net.train()
            total = 0.
            for idx in torch.multinomial(weights,N,replacement=True,generator=rng).split(cfg['batch']):
                target = z[idx]
                pred = net(*batch(data,idx))
                loss = (pred-target).square().mean()+cfg['ccc_weight']*(1-ccc(target,pred).mean())
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(),2.)
                optimizer.step()
                total += float(loss.detach())*len(idx)
                with torch.no_grad():
                    for dst,param in zip(avg.parameters(),net.parameters()):
                        dst.lerp_(param,1-cfg['ema'])
            # Both curves use the very same frozen model in the original units.
            p = evaluate(avg,data,torch.arange(len(y)))
            tr,va = scores(y[:N],p[:N]),scores(y[N:],p[N:])
            criterion = va[0] - cfg['selection_weight']*va[3]
            log.writerow([epoch,total/N,*tr,*va,criterion])
            fp.flush()
            print(mode,seed,epoch,'MSE %.5f %.5f CCC %.4f'%(tr[0],va[0],va[3]),flush=True)
            if criterion < best:
                best = criterion
                torch.save(dict(state=avg.state_dict(),stats=stats,seed=seed,epoch=epoch,
                                mode=mode,channels=cfg['channels']),folder/'best.pt')
                save_predictions(folder/'validation.csv',ids[N:],y[N:],p[N:])
                save_predictions(folder/'train.csv',ids[:N],y[:N],p[:N])
            if criterion < anchor-cfg['min_delta']:
                anchor,wait = criterion,0
            else:
                wait += 1
            if wait >= cfg['patience']:
                break


def load_model(path):
    ck = torch.load(path,weights_only=True,map_location='cpu')
    net = AudioCNN(ck['mode'],ck['channels'])
    net.load_state_dict(ck['state'])
    return net.eval(),ck


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config',type=Path,default=HERE/'config.yml')
    parser.add_argument('--host',choices=['server','local'],default='server')
    parser.add_argument('--data-root',type=Path)
    parser.add_argument('--cache',type=Path)
    parser.add_argument('--output',type=Path)
    parser.add_argument('--mode',choices=['train','prepare','verify','predict'],default='train')
    parser.add_argument('--pool',choices=['mean','mean_var','both'],default='mean_var')
    parser.add_argument('--variant',choices=['main','drop50','uniform_sources'],default='main')
    parser.add_argument('--wav',type=Path)
    parser.add_argument('--save-verification',action='store_true',
                        help='Write verification.json after a successful verification')
    args = parser.parse_args()
    if args.save_verification and args.mode != 'verify':
        parser.error('--save-verification requires --mode verify')
    cfg = yaml.safe_load(args.config.read_text(encoding='utf-8'))
    torch.set_num_threads(cfg['threads'])
    root = args.config.resolve().parent
    out = args.output or root/cfg['output']
    if args.variant!='main':
        if args.pool!='mean_var':
            parser.error('Sensitivity runs use mean_var pooling')
        if args.variant=='drop50':
            cfg['dropout'] = .50
        else:
            cfg['source_power'] = 1.
        out = args.output or out.parent/'sensitivity'/args.variant
    cache = args.cache or root/cfg['cache']
    if args.mode=='predict':
        from audio import spectrum
        if not args.wav:
            parser.error('Specify --wav')
        x = torch.from_numpy(spectrum(args.wav))
        ps = []
        for seed in cfg['seeds']:
            model,ck = load_model(out/f'mean_var_{seed}'/'best.pt')
            s = ck['stats']
            v = features(x,s)
            with torch.no_grad():
                ps.append(model(v[None],torch.tensor([len(v)]))[0]*s['ys']+s['ym'])
        print('valence, arousal',torch.stack(ps).mean(0).tolist())
        return
    if args.mode=='verify':
        from verify import verify
        if args.data_root:
            from audio import prepare
            from tempfile import TemporaryDirectory
            with TemporaryDirectory() as temp:
                path = Path(temp)/'verification.npz'
                prepare(args.data_root,path)
                data = data_from(path)
        elif cache.exists():
            data = data_from(cache)
        else:
            parser.error('Missing feature cache. Prepare it first with --mode prepare --data-root PATH.')
        verify(data,out,cfg,save=args.save_verification)
        return
    if not cache.exists() or args.mode=='prepare' or args.data_root:
        from audio import prepare
        prepare(args.data_root or root/cfg['dataset'][args.host],cache)
    if args.mode=='prepare':
        return
    data = data_from(cache)
    for mode in (['mean_var','mean'] if args.pool=='both' else [args.pool]):
        members = []
        for seed in cfg['seeds']:
            fit(cfg,data,out/f'{mode}_{seed}',mode,seed)
            model,_ = load_model(out/f'{mode}_{seed}'/'best.pt')
            members.append(evaluate(model,data,torch.arange(len(data[0]))))
        pred = torch.stack(members).double().mean(0)
        for part,sl in [('train',slice(N)),('validation',slice(N,None))]:
            save_predictions(out/f'{mode}_{part}.csv', data[0][sl], data[1][sl], pred[sl])
            print(mode, part, 'MSE, CCC_V, CCC_A, mean CCC, RMSE_V, RMSE_A',
                  scores(data[1][sl],pred[sl]))


if __name__=='__main__':
    main()
