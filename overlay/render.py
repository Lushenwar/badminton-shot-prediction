"""Render the prediction overlay onto a demo match at SPEED (0.75x slow motion, audio stretched to match), styled like the BWF score bug.

    python -m overlay.render --match 13 --start 695 --duration 10 --preview --out outputs/videos/match13_695_v8.mp4

One card, always on screen, directly under the score bug. The prediction for stroke k is made from strokes 1..k-1
(cached in outputs/demo_predictions) and becomes current at hit k-1 (+RESULT_HOLD while the previous result shows).
At hit k a small green check / grey cross marks the shot that actually happened (in a 4th row if it wasn't in the
top 3); then the card eases to the next prediction.
On court: one soft glow across the court width at the predicted depth (FRONT / MID / BACK), from zone scores
P_model(zone) x P_data(zone | top shot). Players are cut out with cached person masks; hidden during replays.
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path
import cv2
import numpy as np
import pandas as pd
import yaml
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from overlay import style as S
from overlay.court import COLS, NET, W, apply, is_wide, meters_to_video, pixel_to_meters, prediction_flips, zone_polygons
from overlay.people import person_masks, soft_cutout
from tools.align import Video, load_strokes

# zone code -> depth band (rows of the fitted grid; out-of-court codes join the row beside them)
DEPTH = {**dict.fromkeys([1, 7, 2, 10, 16], 'FRONT'), **dict.fromkeys([5, 8, 6, 11, 15], 'MID'),
         **dict.fromkeys([3, 9, 4, 12, 13, 14], 'BACK')}
_FONTS = {}


def font(size, weight):
    if (size, weight) not in _FONTS:
        f = ImageFont.truetype(S.FONT, size)
        f.set_variation_by_axes([weight])
        _FONTS[size, weight] = f
    return _FONTS[size, weight]


def ease(x):
    x = min(max(x, 0.0), 1.0)
    return 1 - (1 - x) ** 3


def surname(name):
    caps = [t for t in name.split() if t.isupper() and len(t) > 1]
    return (caps[-1] if caps else name.split()[-1]).upper()


def text(img, xy, s, f, fill, alpha=1.0, anchor='lm'):
    """Blend text onto the card (ImageDraw would punch alpha holes for alpha < 1)."""
    if alpha >= 0.999:
        ImageDraw.Draw(img).text(xy, s, font=f, fill=fill, anchor=anchor)
    elif alpha > 0.001:
        layer = Image.new('RGBA', img.size, (0, 0, 0, 0))
        ImageDraw.Draw(layer).text(xy, s, font=f, fill=fill + (int(255 * alpha),), anchor=anchor)
        img.alpha_composite(layer)


def mark(img, x, y, ok, alpha):
    """Small square: white check on green, or white cross on grey."""
    if alpha <= 0.001:
        return
    n = S.MARK
    sq = Image.new('RGBA', (n, n), (S.GREEN if ok else S.MISS) + (255,))
    d = ImageDraw.Draw(sq)
    if ok:
        d.line([(n * .22, n * .52), (n * .42, n * .72), (n * .78, n * .3)], fill=S.WHITE, width=3, joint='curve')
    else:
        d.line([(n * .28, n * .28), (n * .72, n * .72)], fill=S.WHITE, width=3)
        d.line([(n * .72, n * .28), (n * .28, n * .72)], fill=S.WHITE, width=3)
    sq.putalpha(int(255 * alpha))
    img.alpha_composite(sq, (int(x), int(y)))


class Overlay:
    def __init__(self, match):
        key = f'ShuttleSet:{match}'
        self.match = match
        self.cfg = yaml.safe_load((ROOT / 'config/matches.yaml').read_text())[key]
        self.H = meters_to_video(key, self.cfg['scale'])
        self.to_m = pixel_to_meters(key)
        self.flips = dict(zip(['far', 'near'], prediction_flips(self.cfg.get('zone_convention'))))
        self.zone_given_shot = pd.read_csv(ROOT / 'data/zone_given_shot.csv', index_col='shot_type')
        self.events = self._events(match)

    def m(self, x, y):
        """annotation pixels -> court meters, None if missing"""
        return None if np.isnan(x) or np.isnan(y) else apply(self.to_m, [[x, y]])[0]

    def _events(self, match):
        strokes = load_strokes(match)
        t = lambda f: f / self.cfg['annotation_fps'] + self.cfg['offset']
        preds = json.loads((ROOT / f'outputs/demo_predictions/ShuttleSet_{match}.json').read_text())
        by_key = {(int(p['set']), int(p['rally']), float(p['ball_round'])): p for p in preds}
        events = []
        for (s, r), rally in strokes.groupby(['set_num', 'rally']):
            rows = rally.to_dict('records')
            for i in range(1, len(rows)):
                p = by_key.get((s, r, float(rows[i]['ball_round'])))
                if p is None:
                    continue
                prev, cur = rows[i - 1], rows[i]
                hitter = self.m(prev['opponent_location_x'], prev['opponent_location_y'])  # receiver at the previous hit
                probs = p['shot_type_probs']
                ranked = sorted(probs, key=probs.get, reverse=True)
                prior = self.zone_given_shot.loc[ranked[0]]  # P_data(zone | top shot), training matches
                half = None if hitter is None else ('far' if hitter[1] >= NET else 'near')  # lands opposite the hitter
                polys = zone_polygons(half, self.flips[half]) if half else None
                bands, right, total = dict.fromkeys(['FRONT', 'MID', 'BACK'], 0.0), 0.0, 0.0
                for z, v in p['landing_zone_probs'].items():
                    v *= prior[z]
                    bands[DEPTH[int(z)]] += v
                    total += v
                    if polys:  # absolute camera side; the centre column counts half each way
                        cx = polys[int(z)].mean(axis=0)[0]
                        right += v * (0.5 if abs(cx - W / 2) < 0.5 else float(cx > W / 2))
                events.append({'t0': t(prev['frame_num']), 't1': t(cur['frame_num']), 'first': i == 1,
                               'player': surname(p['next_player']), 'probs': probs, 'ranked': ranked,
                               'truth': p['true_shot_type'], 'hit': ranked[0] == p['true_shot_type'],
                               'depth': max(bands, key=bands.get), 'half': half,
                               'lean': 2 * right / total - 1 if polys else 0.0})  # P_right - P_left
        events.sort(key=lambda e: e['t1'])
        for e in events:
            e['switch'] = e['t0'] + (0 if e['first'] else S.RESULT_HOLD)
        return events

    def current(self, now):
        """(previous event, current event, tween 0..1): current is the latest event whose switch time passed."""
        i = max((k for k, e in enumerate(self.events) if e['switch'] <= now), default=None)
        if i is None:
            return None, None, 1.0
        prev = self.events[i - 1] if i > 0 else None
        return prev, self.events[i], ease((now - self.events[i]['switch']) / S.TWEEN)

    # ---- card ----------------------------------------------------------------------
    def card(self, now):
        prev, cur, k = self.current(now)
        result = cur is not None and now >= cur['t1']
        extra = result and cur['truth'] not in cur['ranked'][:3]
        row_y = lambda i: S.HEADER_H + S.SEP + i * (S.ROW_H + S.SEP)
        img = Image.new('RGBA', (S.CARD_W, row_y(4)), (0, 0, 0, 0))  # fixed size; the 4th row is see-through when empty
        d = ImageDraw.Draw(img)
        d.rectangle([0, 0, S.CARD_W, row_y(3) - S.SEP - 1], fill=S.SEPARATOR)  # separators behind header + 3 rows
        d.rectangle([0, 0, S.CARD_W, S.HEADER_H - 1], fill=S.HEADER_BG)
        d.rectangle([0, 0, S.EDGE_W - 1, S.HEADER_H - 1], fill=S.YELLOW)
        fh = font(S.HEADER_SIZE, S.BOLD)
        cy = S.HEADER_H / 2
        if cur is not None:
            title = lambda e: f"AI · {e['player']}'S NEXT SHOT"
            changes = prev is not None and prev['player'] != cur['player'] and k < 1
            if changes:
                text(img, (S.EDGE_W + 10, cy), title(prev), fh, S.WHITE, 1 - k)
            text(img, (S.EDGE_W + 10, cy), title(cur), fh, S.WHITE, k if changes else 1.0)
            done = [e for e in self.events if e['t1'] <= now]
            text(img, (S.CARD_W - 10, cy), f'{sum(e["hit"] for e in done)}/{len(done)}', fh, S.TALLY, anchor='rm')
        fr, fp = font(S.ROW_SIZE, S.BLACK), font(S.ROW_SIZE, S.BOLD)
        bar_w = S.CARD_W - S.BOX_W
        shots = (cur['ranked'][:3] + [cur['truth'] if extra else None]) if cur else [None] * 3
        for i, shot in enumerate(shots):
            y = row_y(i)
            if i == 3:
                if shot is None:
                    break
                d.rectangle([0, y - S.SEP, S.CARD_W, y - 1], fill=S.SEPARATOR)
            d.rectangle([0, y, S.CARD_W, y + S.ROW_H - 1], fill=S.ROW_BG)
            if shot is None:
                continue
            old = prev['ranked'][i] if prev is not None and i < 3 else shot
            p_old = prev['probs'][old] if prev is not None and i < 3 else cur['probs'][shot]
            p = p_old + (cur['probs'][shot] - p_old) * k
            d.rectangle([0, y, int(bar_w * p), y + S.ROW_H - 1], fill=S.ROW_FILL)
            cy = y + S.ROW_H / 2
            for label, a in ([(old, 1 - k), (shot, k)] if old != shot and k < 1 else [(shot, 1.0)]):
                text(img, (12, cy), label.upper(), fr, S.TEXT, a)
            top = i == 0
            d.rectangle([S.CARD_W - S.BOX_W, y, S.CARD_W, y + S.ROW_H - 1], fill=S.YELLOW if top else S.BOX)
            text(img, (S.CARD_W - S.BOX_W / 2, cy), f'{p * 100:.0f}%', fp, S.TEXT if top else S.WHITE, anchor='mm')
            if result and shot == cur['truth']:
                mark(img, S.CARD_W - S.BOX_W - S.MARK - 6, cy - S.MARK / 2, cur['hit'], min(1.0, (now - cur['t1']) / S.MARK_IN))
        return img

    # ---- court glow ----------------------------------------------------------------
    def glow_params(self, e):
        """Glow centre (x, y in court meters) and lateral width: predicted depth, leaning toward the likelier side."""
        d = S.DEPTH_CENTER[e['depth']]
        x = np.clip(W / 2 + e['lean'] * S.LEAN_SHIFT, COLS[0], COLS[3])  # stay inside the singles lines
        return np.array([x, NET - d if e['half'] == 'far' else NET + d, S.GLOW_SIGMA_X * (1 - S.LEAN_NARROW * abs(e['lean']))])

    def glow_alpha(self, x, y, sx):
        ppm, x0, y0 = 40, -2.0, -2.0                                        # meters canvas, 2 m margin
        xs = (np.arange(int((W + 4) * ppm)) + 0.5) / ppm + x0
        ys = (np.arange(int((2 * NET + 4) * ppm)) + 0.5) / ppm + y0
        g = np.exp(-((xs[None, :] - x) ** 2) / (2 * sx ** 2) - ((ys[:, None] - y) ** 2) / (2 * S.GLOW_SIGMA_D ** 2))
        to_m = np.array([[1 / ppm, 0, x0], [0, 1 / ppm, y0], [0, 0, 1]])
        return cv2.warpPerspective(g.astype(np.float32) * S.GLOW_PEAK, self.H @ to_m, (1920, 1080))

    def glow(self, frame, now, alpha, cutout):
        prev, cur, k = self.current(now)
        if cur is None or cur['half'] is None or alpha <= 0.01:
            return
        q = self.glow_params(cur)
        if prev is not None and prev['half'] and k < 1:  # glide from the previous spot over TWEEN
            q = self.glow_params(prev) + (q - self.glow_params(prev)) * k
        key = tuple(np.round(q, 3))
        if getattr(self, '_glow_key', None) != key:
            self._glow_key, self._glow = key, self.glow_alpha(*q)
        a = (self._glow * alpha * cutout)[:, :, None]
        f = frame.astype(np.float32) / 255
        c = np.array(S.GLOW[::-1], np.float32) / 255
        frame[:] = ((1 - (1 - f) * (1 - c * a)) * 255).astype(np.uint8)  # screen blend: only brightens

    def compose(self, frame, now, wide=1.0, cutout=1.0):
        self.glow(frame, now, wide, cutout)
        card = np.asarray(self.card(now)).astype(np.float32)
        h, w = card.shape[:2]
        roi = frame[S.CARD_Y:S.CARD_Y + h, S.CARD_X:S.CARD_X + w].astype(np.float32)
        a = card[:, :, 3:4] / 255
        frame[S.CARD_Y:S.CARD_Y + h, S.CARD_X:S.CARD_X + w] = (roi * (1 - a) + card[:, :, 2::-1] * a).astype(np.uint8)
        return frame


def render(match, start, duration, preview, out):
    if out.exists():
        raise SystemExit(f'{out} exists; previews are never overwritten. Pass a new --out.')
    ov = Overlay(match)
    video = Video(ROOT / ov.cfg['video'])
    fps = video.fps
    first, count = round(start * fps), int(duration * fps)
    masks = person_masks(video, first, count, f'match{match}')
    size = (960, 540) if preview else (1920, 1080)
    out.parent.mkdir(parents=True, exist_ok=True)
    ff = subprocess.Popen(['ffmpeg', '-v', 'error', '-f', 'rawvideo', '-pix_fmt', 'bgr24', '-s', f'{size[0]}x{size[1]}',
                           '-r', str(fps), '-i', '-', '-ss', str(start), '-t', str(duration), '-i', str(ROOT / ov.cfg['video']),
                           '-map', '0:v', '-map', '1:a?', '-af', f'atempo={S.SPEED}', '-c:v', 'libx264', '-crf', '18', '-preset', 'veryfast' if preview else 'slow',
                           '-pix_fmt', 'yuv420p', '-c:a', 'aac', '-shortest', str(out)], stdin=subprocess.PIPE)
    video.cap.set(cv2.CAP_PROP_POS_FRAMES, first)
    frames, wide = [], 1.0   # frames: (source index, frame, wide flag) for the last two source frames read
    for n in range(int(count / S.SPEED)):
        x = n * S.SPEED                      # source frame position of output frame n
        i, k = int(x), x - int(x)
        while not frames or frames[-1][0] < min(i + 1, count - 1):
            ok, f = video.cap.read()
            f = f if ok else frames[-1][1]
            frames = frames[-1:] + [(len(frames) and frames[-1][0] + 1, f, is_wide(f, ov.H))]
        (_, a, wa), (_, b, _) = frames[0] if frames[0][0] == i else frames[-1], frames[-1]
        frame = cv2.addWeighted(a, 1 - k, b, k, 0) if k > 0.02 else a.copy()  # blend for smooth slow motion
        wide = float(np.clip(wide + (1 if wa else -1) * S.SPEED / (S.WIDE_FADE * fps), 0, 1))
        ov.compose(frame, start + x / fps, wide, soft_cutout(masks[min(i, count - 1)]))
        if preview:
            frame = cv2.resize(frame, size, interpolation=cv2.INTER_AREA)
        ff.stdin.write(frame.tobytes())
    ff.stdin.close()
    ff.wait()
    print('Wrote', out.relative_to(ROOT))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--match', type=int, default=13)
    ap.add_argument('--start', type=float, required=True, help='video seconds')
    ap.add_argument('--duration', type=float, default=10)
    ap.add_argument('--preview', action='store_true', help='540p, fast encode')
    ap.add_argument('--out', type=Path, required=True, help='new file; existing files are never overwritten')
    a = ap.parse_args()
    render(a.match, a.start, a.duration, a.preview, a.out.resolve())


if __name__ == '__main__':
    main()
