"""Small real-data CPU overfit test with checkpoint reload verification."""
import asyncio
from pathlib import Path
import torch
from tqdm import trange
import qualia
from .data import prepare, examples
from .model import ShotTransformer
from .train import collate, seed_everything, step, save_checkpoint


def main():
    torch.set_num_threads(4)
    seed_everything(7)
    data, _, players = prepare(Path('../shuttle-source'))
    train = examples(data, 'train')
    batch = collate(train[:16])
    model = ShotTransformer(len(players), d_model=32, player_dim=16, layers=2, heads=4, dropout=0.0)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.002)
    model.eval()
    with torch.no_grad():
        initial = float(step(model, batch)[1])
    model.train()
    for i in trange(300, desc='CPU smoke steps'):
        optimizer.zero_grad(set_to_none=True)
        _, loss, _ = step(model, batch)
        if not torch.isfinite(loss):
            raise RuntimeError(f'Non-finite smoke loss at step {i}')
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
    model.eval()
    with torch.no_grad():
        final_outputs, final_loss, _ = step(model, batch)
        final = float(final_loss)
    path = Path('outputs/smoke/checkpoint.pt')
    save_checkpoint(path, model, players, 1)
    checkpoint = torch.load(path, map_location='cpu', weights_only=False)
    restored = ShotTransformer(**checkpoint['model_config'])
    restored.load_state_dict(checkpoint['state_dict'])
    restored.eval()
    with torch.no_grad():
        reloaded = step(restored, batch)[0]
    if final >= initial or not all(torch.allclose(a, b, atol=1e-6) for a, b in zip(final_outputs, reloaded)):
        raise AssertionError('Smoke loss did not fall or checkpoint reload changed predictions')
    rows = [{'initial_loss': initial, 'final_loss': final, 'steps': 300, 'checkpoint_reload_matches': True}]
    async def record():
        return await qualia.table('badminton-cpu-smoke', title='CPU training smoke test').write(rows)
    receipt = asyncio.run(record())
    print('CPU smoke passed:', rows[0], 'evidence:', receipt)


if __name__ == '__main__':
    main()
