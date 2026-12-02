from pathlib import Path
import sys
import numpy as np
import torch
sys.path.insert(0, 'badminton-shot-prediction')
from src.data import prepare, examples, token_array
from src.train import collate, to_device
from src.campaign import load_model
from src.inference import Predictor

torch.set_num_threads(4)
torch.set_float32_matmul_precision('highest')
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
torch.backends.cuda.enable_flash_sdp(False)
torch.backends.cuda.enable_mem_efficient_sdp(False)
root = Path('badminton-shot-prediction')
data, _, _ = prepare(Path('shuttle-source'))
sample = examples(data, 'test')[0]
paths = [root / 'outputs/checkpoints' / f'ensemble_seed{seed}.pt' for seed in [17, 29, 43]]
predictor = Predictor(paths)
actual = predictor.predict(sample['context'], sample['target']['player_name'])
batch = collate([sample])
arrays = [[], [], []]
for path in paths:
    model = load_model(path, 'cuda')
    model.eval()
    device_batch = to_device(batch, 'cuda')
    with torch.no_grad():
        a,b,c = model(device_batch['tokens'], device_batch['lengths'], device_batch['next_player'])
    arrays[0].append(a.softmax(-1).cpu().numpy()[0])
    arrays[1].append(b.softmax(-1).cpu().numpy()[0])
    arrays[2].append(c.sigmoid().cpu().numpy()[0])
    cpu_model = load_model(path, 'cpu'); cpu_model.eval()
    with torch.no_grad():
        cpu_a, cpu_b, cpu_c = cpu_model(batch['tokens'], batch['lengths'], batch['next_player'])
    print(path.name, 'device shot diff', float((a.cpu().softmax(-1) - cpu_a.softmax(-1)).abs().max()), 'zone diff', float((b.cpu().softmax(-1) - cpu_b.softmax(-1)).abs().max()))
for label, observed, values in zip(['shot', 'zone', 'end'], [list(actual['shot_type_probs'].values()), list(actual['landing_zone_probs'].values()), actual['rally_end_prob']], arrays):
    expected = np.mean(values, axis=0)
    print(label, 'max_abs_difference', np.max(np.abs(np.asarray(observed)-expected)))
    print('cpu:', observed, 'cuda:', expected)
print('next player:', sample['target']['player_name'], 'encoded:', int(batch['next_player'][0]), 'predictor:', predictor.player_ids.get(sample['target']['player_name'], 0))
print('context token array:', token_array(sample['context']))
