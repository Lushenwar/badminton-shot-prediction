"""One-command training, evaluation, and video handoff campaign.

Run on CUDA: python -m src.campaign --source ../shuttle-source --max-hours 4
Use --quick --device cpu --no-record for a short end-to-end integration test.
"""
from __future__ import annotations
import argparse
import asyncio
import csv
import json
import logging
import os
from pathlib import Path
import subprocess
import time
import numpy as np
import torch
from tqdm import tqdm
from .baselines import FrequencyBaseline
from .data import ROOT, LABELS, prepare, examples
from .evaluate import metrics, model_probabilities
from .model import ShotTransformer
from .train import loader, seed_everything, to_device, step, save_checkpoint


def log_setup(output):
    output.mkdir(parents=True, exist_ok=True)
    log = logging.getLogger('campaign')
    log.setLevel(logging.INFO)
    for handler in [logging.StreamHandler(), logging.FileHandler(output / 'campaign.log', encoding='utf-8')]:
        handler.setFormatter(logging.Formatter('%(asctime)s %(message)s'))
        log.addHandler(handler)
    return log


def load_model(path, device):
    ckpt = torch.load(path, map_location=device, weights_only=False)
    model = ShotTransformer(**ckpt['model_config']).to(device)
    model.load_state_dict(ckpt['state_dict'])
    return model


async def train_run(name, config, seed, train_data, valid_data, players, device, output, history, deadline, quick, log):
    seed_everything(seed)
    model = ShotTransformer(num_players=len(players), **{k: config[k] for k in ['d_model','player_dim','layers','heads','dropout','use_player']}).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=config['lr'], weight_decay=0.01)
    best, stale = float('inf'), 0
    best_path = output / 'checkpoints' / f'{name}_best.pt'
    last_path = output / 'checkpoints' / f'{name}_latest.pt'
    csv_path = output / 'curves.csv'
    for epoch in range(1, (2 if quick else 13)):
        if time.monotonic() >= deadline:
            log.info('Time budget reached before %s epoch %d', name, epoch)
            break
        model.train()
        losses = []
        for batch in tqdm(loader(train_data, 64, shuffle=True), desc=f'{name} epoch {epoch}', leave=False):
            batch = to_device(batch, device)
            opt.zero_grad(set_to_none=True)
            _, loss, _ = step(model, batch, config['zone_weight'], config['end_weight'])
            if not torch.isfinite(loss):
                save_checkpoint(last_path, model, players, epoch, {'failure': 'nonfinite_loss'})
                raise RuntimeError(f'Non-finite loss in {name} at epoch {epoch}')
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            if not torch.isfinite(norm):
                raise RuntimeError(f'Non-finite gradients in {name} at epoch {epoch}')
            opt.step()
            losses.append(float(loss.detach()))
            if quick and len(losses) >= 3:
                break
            if time.monotonic() >= deadline:
                break
        if not losses:
            break
        save_checkpoint(last_path, model, players, epoch)
        val = metrics(valid_data, model_probabilities(model, valid_data, device))
        record = {'run': name, 'seed': seed, 'epoch': epoch, 'train_loss': float(np.mean(losses)), 'val_shot_nll': val['shot_nll'], 'val_zone_nll': val['zone_nll'], 'val_top1': val['top1'], 'val_top3': val['top3'], 'val_end_auc': val['end_auc']}
        if not all(np.isfinite(x) for x in [record['train_loss'], record['val_shot_nll'], record['val_zone_nll'], record['val_end_auc']]):
            raise RuntimeError(f'Non-finite validation metric in {name}')
        exists = csv_path.exists()
        with csv_path.open('a', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=list(record))
            if not exists:
                writer.writeheader()
            writer.writerow(record)
        if history is not None:
            await history.write([record], row_ids=[f'{name}:epoch-{epoch}'])
            await history.flush()
        log.info('%s epoch=%d train_loss=%.4f val_shot_nll=%.4f', name, epoch, record['train_loss'], val['shot_nll'])
        if val['shot_nll'] < best - 0.0001:
            best, stale = val['shot_nll'], 0
            save_checkpoint(best_path, model, players, epoch, {'validation_shot_nll': best, 'training_config': config})
        else:
            stale += 1
        if stale >= 3:
            break
    if not best_path.exists():
        raise RuntimeError(f'{name} did not produce a valid checkpoint')
    return best_path, best


def ensemble_probabilities(paths, rows, device):
    predictions = [model_probabilities(load_model(path, device), rows, device) for path in paths]
    return tuple(np.mean([x[i] for x in predictions], axis=0) for i in range(3))


def write_predictions(rows, probabilities, output):
    shot, zone, end = probabilities
    records = []
    for item, a, b, c in zip(rows, shot, zone, end):
        previous, target = item['context'][-1], item['target']
        records.append({'match_id': target['match_id'], 'set': target['set_num'], 'rally': target['rally'], 'previous_ball_round': previous['ball_round'], 'previous_time': previous['time'], 'previous_frame_num': previous['frame_num'], 'ball_round': target['ball_round'], 'time': target['time'], 'frame_num': target['frame_num'], 'next_player': target['player_name'], 'shot_type_probs': dict(zip(LABELS, map(float, a))), 'landing_zone_probs': {str(i+1): float(p) for i,p in enumerate(b)}, 'rally_end_prob': float(c), 'true_shot_type': target['shot_type'], 'true_landing_area': target['landing_area'], 'landing_x': None if np.isnan(target['landing_x']) else float(target['landing_x']), 'landing_y': None if np.isnan(target['landing_y']) else float(target['landing_y'])})
    target_dir = output / 'demo_predictions'
    target_dir.mkdir(parents=True, exist_ok=True)
    for match in sorted({x['match_id'] for x in records}):
        with (target_dir / (match.replace(':','_') + '.json')).open('w') as f:
            json.dump([x for x in records if x['match_id'] == match], f, ensure_ascii=False)
    ranked = sorted(records, key=lambda x: x['shot_type_probs'][x['true_shot_type']], reverse=True)[:10]
    with (output / 'best_calls.csv').open('w', newline='') as f:
        keys = ['match_id','set','rally','ball_round','time','frame_num','next_player','true_shot_type','actual_probability','shot_type_probs']
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        for row in ranked:
            writer.writerow({**{k: row[k] for k in keys if k in row}, 'actual_probability': row['shot_type_probs'][row['true_shot_type']], 'shot_type_probs': json.dumps(row['shot_type_probs'])})


async def main(args):
    torch.set_num_threads(4)
    device = torch.device(args.device)
    if args.device == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable; refusing to run the GPU campaign on CPU')
    output = args.output
    if (output / 'curves.csv').exists() or (output / 'results.csv').exists():
        raise FileExistsError(f'Campaign output already exists in {output}; choose a new --output directory')
    output.mkdir(parents=True, exist_ok=True)
    log = log_setup(output)
    started = time.monotonic()
    deadline = started + args.max_hours * 3600
    training_deadline = deadline - (0 if args.quick else max(180, args.max_hours * 3600 * 0.10))
    sweep_deadline = started + (training_deadline - started) * 0.50
    data, split, players = prepare(args.source)
    groups = {name: examples(data, name) for name in ['train','validation','test','demo']}
    if args.quick:
        groups = {k: v[:256] for k, v in groups.items()}
    if min(map(len, groups.values())) == 0:
        raise RuntimeError('Empty split')
    log.info('Examples by split: %s', {k: len(v) for k,v in groups.items()})
    table = history = None
    if not args.no_record:
        import qualia
        table = qualia.table('badminton-area-evaluation', title='Held-out area model comparison')
        history = qualia.table('badminton-area-training-history', title='Training and validation metrics')
    results = []
    for kind in ['global', 'per_player']:
        baseline = FrequencyBaseline(per_player=kind == 'per_player').fit(groups['train'])
        for partition in ['test','demo']:
            results.append({'model': kind, 'partition': partition, **metrics(groups[partition], baseline.probabilities(groups[partition]))})
    base = dict(d_model=128, player_dim=32, layers=4, heads=4, dropout=0.1, use_player=True, lr=0.0003, zone_weight=1.0, end_weight=0.3)
    configs = [base, {**base,'d_model':192,'heads':6}, {**base,'lr':0.0006}, {**base,'player_dim':64}, {**base,'dropout':0.2}, {**base,'zone_weight':0.5,'end_weight':0.6}]
    if args.quick:
        configs = [{**base, 'd_model':32, 'layers':1, 'player_dim':16}]
    candidates = []
    for i, config in enumerate(configs):
        now = time.monotonic()
        run_deadline = deadline if args.quick else now + max(0, sweep_deadline - now) / (len(configs) - i)
        path, score = await train_run(f'sweep_{i}', config, 17, groups['train'], groups['validation'], players, device, output, history, run_deadline, args.quick, log)
        candidates.append((score, config, str(path)))
        if not args.quick and time.monotonic() >= sweep_deadline:
            log.warning('Stopping sweep early to reserve time for final models')
            break
    score, best, _ = min(candidates, key=lambda x: x[0])
    (output / 'selected_config.json').write_text(json.dumps({'config': best, 'validation_shot_nll': score, 'sweep_runs_completed': len(candidates)}, indent=2))
    ablated = {**best, 'use_player': False}
    now = time.monotonic()
    ablation_deadline = deadline if args.quick else now + max(0, training_deadline - now) / 4
    ablation_path, _ = await train_run('ablation', ablated, 17, groups['train'], groups['validation'], players, device, output, history, ablation_deadline, args.quick, log)
    paths = []
    seeds = [17] if args.quick else [17, 29, 43]
    for i, seed in enumerate(seeds):
        now = time.monotonic()
        run_deadline = deadline if args.quick else now + max(0, training_deadline - now) / (len(seeds) - i)
        path, _ = await train_run(f'ensemble_seed{seed}', best, seed, groups['train'], groups['validation'], players, device, output, history, run_deadline, args.quick, log)
        destination = output / 'checkpoints' / f'ensemble_seed{seed}.pt'
        destination.write_bytes(path.read_bytes())
        paths.append(destination)
    for name, paths_to_use in [('ablation', [ablation_path]), ('ensemble', paths), ('single_seed', [paths[0]])]:
        for partition in ['test','demo']:
            probs = ensemble_probabilities(paths_to_use, groups[partition], device)
            results.append({'model': name, 'partition': partition, **metrics(groups[partition], probs)})
            if name == 'ensemble' and partition == 'demo':
                write_predictions(groups[partition], probs, output)
    if not args.quick:
        demo_columns = ['match_id','set_num','rally','ball_round','time','frame_num','hit_x','hit_y','landing_x','landing_y','player_location_x','player_location_y','opponent_location_x','opponent_location_y']
        data[data.partition.eq('demo')][demo_columns].to_csv(output/'demo_predictions/demo_pixel_coordinates.csv', index=False)
        import pandas as pd
        homographies = pd.read_csv(args.source/'ShuttleSet/set/homography.csv')
        demo_ids = [int(match.split(':')[1]) for match in split['demo']]
        selected = homographies[homographies.id.isin(demo_ids)]
        if len(selected) != len(demo_ids):
            raise ValueError('Demo homography metadata missing')
        selected.to_csv(ROOT/'data/demo_homographies.csv', index=False)
        (ROOT/'data/upstream_LICENSE.txt').write_text((args.source/'LICENSE').read_text())
    with (output / 'results.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(results[0]))
        writer.writeheader(); writer.writerows(results)
    if table is not None:
        receipt = await table.write(results, row_ids=[f"{x['model']}:{x['partition']}" for x in results])
        await table.flush()
        log.info('Evaluation evidence %s', receipt)
    from .inference import Predictor
    sample = groups['test'][0]
    check = Predictor(paths).predict(sample['context'], sample['target']['player_name'])
    expected = ensemble_probabilities(paths, [sample], device)
    # Fused CPU and CUDA attention kernels can differ slightly in floating-point output.
    if not np.allclose(list(check['shot_type_probs'].values()), expected[0][0], atol=1e-3, rtol=0) or not np.allclose(list(check['landing_zone_probs'].values()), expected[1][0], atol=1e-3, rtol=0) or not np.isclose(check['rally_end_prob'], expected[2][0], atol=1e-3, rtol=0):
        raise AssertionError('CPU inference disagrees with evaluation')
    from .analysis import create_figures
    create_figures(data, groups, paths, results, output, device, quick=args.quick)
    if not args.quick:
        if output.resolve() == (ROOT / 'outputs').resolve():
            from .handoff import write_readme
            write_readme(results, split, output)
        else:
            log.info('Custom output directory: leaving the repository README unchanged')
        for pattern in ['sweep_*_best.pt','sweep_*_latest.pt','ensemble_seed*_best.pt','ensemble_seed*_latest.pt','ablation_latest.pt']:
            for path in (output / 'checkpoints').glob(pattern):
                path.unlink()
    log.info('Campaign finished; results saved to %s', output)
    if args.push:
        env = os.environ.copy()
        env.update({'GIT_TERMINAL_PROMPT':'0', 'GIT_CONFIG_COUNT':'2', 'GIT_CONFIG_KEY_0':'http.extraHeader', 'GIT_CONFIG_VALUE_0':'Authorization: Basic ' + env.get('QUALIA_GITHUB_BASIC',''), 'GIT_CONFIG_KEY_1':'http.followRedirects', 'GIT_CONFIG_VALUE_1':'false'})
        files = ['.gitignore','README.md','requirements.txt','config','src','data','outputs']
        subprocess.run(['git','add',*files], cwd=ROOT, check=True, env=env)
        subprocess.run(['git','-c','user.name=Qualia','-c','user.email=noreply@quadrillion.io','commit','-m','Train area-based shot prediction models','-m','Co-authored-by: Qualia <noreply@quadrillion.io>'], cwd=ROOT, check=True, env=env)
        subprocess.run(['git','push','-u','origin','main'], cwd=ROOT, check=True, env=env)


def cli():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, default=ROOT.parent / 'shuttle-source')
    parser.add_argument('--output', type=Path, default=ROOT / 'outputs')
    parser.add_argument('--device', choices=['cpu','cuda'], default='cuda')
    parser.add_argument('--max-hours', type=float, default=4.0)
    parser.add_argument('--quick', action='store_true')
    parser.add_argument('--no-record', action='store_true')
    parser.add_argument('--push', action='store_true')
    args = parser.parse_args()
    asyncio.run(main(args))


if __name__ == '__main__':
    cli()
