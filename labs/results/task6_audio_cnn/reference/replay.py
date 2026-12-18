"""Optional CPU replay of the earlier course model at epoch 24."""
from pathlib import Path
import argparse
import sys
import csv
import numpy as np
import torch
import yaml

parser = argparse.ArgumentParser()
parser.add_argument('project', type=Path, help='Previous course package with pytorch_5')
parser.add_argument('omg',type=Path)
args = parser.parse_args()
sys.path.insert(0,str(args.project.resolve()))
from pytorch_5.AEmotionNet.models.stp_net import STPNet
from pytorch_5.common.audio_processor import LibrosaAudioProcessor
from pytorch_5.common.batcher.batch_primitives import pad_spectrograms
from pytorch_5.common.datasets_parsers.av_parser import AVDBParser

torch.set_num_threads(4)
folder = Path(__file__).resolve().parent
cfg = yaml.safe_load((args.project/'pytorch_5/AEmotionNet/reference_stpnet.yml').read_text('utf8'))
processor = LibrosaAudioProcessor(**cfg['preproc']['audio'])
net = STPNet()
ck = torch.load(args.project/cfg['test']['file_model'],weights_only=True,map_location='cpu')
net.load_state_dict(ck['model_state_dict'])
net.eval()
frames = args.omg/'frames'
with torch.no_grad():
    for split in ['valid','train']:
        clips = AVDBParser(str(frames),args.omg/f'{split}_data_with_landmarks.txt',
                           max_num_samples=1,load_landmarks=False).get_data()
        with (folder/f'{split}_replay.csv').open('w',newline='') as fp:
            w = csv.writer(fp)
            w.writerow(['clip_id','gt_valence','gt_arousal','pred_valence','pred_arousal'])
            for i in range(0,len(clips),8):
                if i%256==0:
                    print(split,i,len(clips),flush=True)
                batch = clips[i:i+8]
                x = pad_spectrograms([processor.process(g.wav_rel_path).numpy() for g in batch])
                p = net(torch.from_numpy(x)).numpy()
                if ck['config_data'].get('target_order') != 'valence_arousal':
                    p = p[:,::-1]
                for g,r in zip(batch,p):
                    w.writerow([Path(g.folder_rel_path).relative_to(frames).as_posix(),
                                g.valence,g.arousal,*r.tolist()])
