"""Render the prediction overlay onto a demo match.

    python -m overlay.render --match 13 --start 695 --duration 10 --preview

Timeline for a prediction about stroke k (made from strokes 1..k-1, cached in outputs/demo_predictions):
  hit k-1 -> hit k : card shows the shot-type prediction
  hit k            : reveal (true bar, badge, counter), card holds REVEAL_HOLD
  hit k -> hit k+1 : zone heatmap for where stroke k lands (k's flight)
  hit k+1          : ring at k's landing point (rally-ending strokes: END_REVEAL_DELAY after hit k, with reason)
The overlay fades out whenever the court lines don't match (replays, close-ups).
"""
import argparse
import json
import subprocess
import sys
from functools import lru_cache
from pathlib import Path
import cv2
import numpy as np
import yaml
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from overlay import style as S
from overlay.court import NET, apply, is_wide, meters_to_video, pixel_to_meters, prediction_flips, zone_polygons
from tools.align import Video, load_strokes

FONTS = {}


def font(size, bold=False):
    key = (size, bold)
    if key not in FONTS:
        FONTS[key] = ImageFont.truetype(S.FONT_BOLD if bold else S.FONT_REGULAR, size)
    return FONTS[key]


def ease_out(x):
    x = min(max(x, 0.0), 1.0)
    return 1 - (1 - x) ** 3


def fade(now, start, end):
    """0..1 envelope with FADE-second ramps at both ends."""
    if now < start or now > end:
        return 0.0
    return min(1.0, (now - start) / S.FADE, (end - now) / S.FADE)


def surname(name):
    caps = [t for t in name.split() if t.isupper() and len(t) > 1]
    return (caps[-1] if caps else name.split()[-1]).upper()


# ---- data -------------------------------------------------------------------
def build_events(match, cfg):
    strokes = load_strokes(match)
    t = lambda f: f / cfg['annotation_fps'] + cfg['offset']
    preds = json.loads((ROOT / f'outputs/demo_predictions/ShuttleSet_{match}.json').read_text())
    by_key = {(int(p['set']), int(p['rally']), float(p['ball_round'])): p for p in preds}
    to_m = pixel_to_meters(f'ShuttleSet:{match}')
    events = []
    for (s, r), rally in strokes.groupby(['set_num', 'rally']):
        rows = rally.to_dict('records')
        for i in range(1, len(rows)):
            p = by_key.get((s, r, float(rows[i]['ball_round'])))
            if p is None:
                continue
            last = i == len(rows) - 1
            hitter = rows[i]
            hy = apply(to_m, [[hitter['player_location_x'], hitter['player_location_y']]])[0, 1]
            probs = p['shot_type_probs']
            ranked = sorted(probs, key=probs.get, reverse=True)
            events.append({
                't0': t(rows[i - 1]['frame_num']), 't1': t(rows[i]['frame_num']),
                't2': t(rows[i + 1]['frame_num']) if not last else t(rows[i]['frame_num']) + S.END_REVEAL_DELAY,
                'player': surname(p['next_player']), 'probs': probs, 'ranked': ranked, 'truth': p['true_shot_type'],
                'zones': {int(k): v for k, v in p['landing_zone_probs'].items()},
                'land_half': 'far' if hy >= NET else 'near', 'end_prob': p['rally_end_prob'],
                'landing': (rows[i]['landing_x'], rows[i]['landing_y']),
                'reason': S.LOSE_REASON.get(rows[i].get('lose_reason')) if last else None,
                'hit': ranked[0] == p['true_shot_type'], 'top3': p['true_shot_type'] in ranked[:3]})
    return sorted(events, key=lambda e: e['t1'])


# ---- layers -------------------------------------------------------------------
def panel(w, h):
    img = Image.new('RGBA', (w, h), (0, 0, 0, 0))
    ImageDraw.Draw(img).rounded_rectangle([0, 0, w - 1, h - 1], S.RADIUS, fill=S.PANEL, outline=S.BORDER, width=1)
    return img


def paste(frame, layer, xy, alpha):
    """Alpha-composite an RGBA PIL layer onto a BGR uint8 frame at xy."""
    if alpha <= 0:
        return
    a = np.asarray(layer).astype(np.float32)
    x, y = xy
    h, w = a.shape[:2]
    roi = frame[y:y + h, x:x + w].astype(np.float32)
    k = a[:, :, 3:4] / 255 * alpha
    frame[y:y + h, x:x + w] = (roi * (1 - k) + a[:, :, 2::-1] * k).astype(np.uint8)


def card(e, now, reveal):
    rows = e['ranked'][:4]
    if reveal and e['truth'] not in rows:
        rows = rows[:3] + [e['truth']]
    h = 92 + 52 * len(rows) + (40 if e['end_prob'] > S.END_CHIP_MIN else 0)
    img = panel(S.CARD_W, h)
    d = ImageDraw.Draw(img)
    d.text((24, 20), 'AI PREDICTS', font=font(18, True), fill=S.ACCENT)
    d.text((24, 44), e['player'], font=font(26, True), fill=S.WHITE)
    grow = ease_out((now - e['t0']) / S.BAR_ANIM)
    for i, shot in enumerate(rows):
        y = 92 + 52 * i
        p = e['probs'][shot]
        colour = S.ACCENT if i == 0 else (200, 200, 200)
        if reveal and shot == e['truth']:
            colour = S.GREEN if e['hit'] else (S.AMBER if e['top3'] else S.RED)
        d.text((24, y), shot.upper(), font=font(17, True), fill=S.WHITE)
        d.text((S.CARD_W - 24, y), f'{p * 100:4.0f}%', font=font(17, True), fill=S.WHITE, anchor='ra')
        d.rounded_rectangle([24, y + 26, S.CARD_W - 24, y + 34], 4, fill=(255, 255, 255, 30))
        d.rounded_rectangle([24, y + 26, 24 + max(8, (S.CARD_W - 48) * p * grow), y + 34], 4, fill=colour + (255,))
    if e['end_prob'] > S.END_CHIP_MIN:
        d.text((24, h - 36), f'Rally ends: {e["end_prob"] * 100:.0f}%', font=font(16), fill=S.ACCENT)
    if reveal:
        colour, mark = (S.GREEN, 'CALLED IT') if e['hit'] else ((S.AMBER, 'TOP 3') if e['top3'] else (S.RED, 'MISSED'))
        d.text((S.CARD_W - 24, 26), mark, font=font(18, True), fill=colour, anchor='ra')
    return img


def counter(hits, total):
    pct = f'{100 * hits / total:.0f}%' if total else '—'
    img = panel(400, 76)
    d = ImageDraw.Draw(img)
    d.text((20, 12), f'AI CALLS  {hits} / {total}  ·  {pct}', font=font(22, True), fill=S.WHITE)
    d.text((20, 44), f'random guess: {S.RANDOM_GUESS}', font=font(15), fill=(180, 180, 180))
    return img


@lru_cache(maxsize=64)
def heat_alpha(key, zones_items, half, flip, H_bytes):
    """Feathered zone-probability map warped onto the floor, float32 HxW in 0..1."""
    zones = dict(zones_items)
    H = np.frombuffer(H_bytes).reshape(3, 3)
    ppm, x0, y0 = 40, -1.5, -1.5                       # canvas: 40 px per meter, 1.5 m margin
    canvas = np.zeros((int(16.4 * ppm), int(9.1 * ppm)), np.float32)
    top = max(zones.values())
    for code, poly in zone_polygons(half, flip).items():
        pts = np.round((poly - [x0, y0]) * ppm).astype(np.int32)
        cv2.fillPoly(canvas, [pts], float(zones[code] / top))
    canvas = cv2.GaussianBlur(canvas, (0, 0), S.HEAT_BLUR * ppm)
    to_m = np.array([[1 / ppm, 0, x0], [0, 1 / ppm, y0], [0, 0, 1]])
    return cv2.warpPerspective(canvas, H @ to_m, (1920, 1080))


def ring(frame, xy_m, H, age, text=None):
    k = age / S.RING_LIFE
    if not 0 <= k <= 1:
        return
    a = 1 - k
    circle = np.c_[np.cos(np.linspace(0, 2 * np.pi, 64)), np.sin(np.linspace(0, 2 * np.pi, 64))]
    pts = np.round(apply(H, xy_m + circle * (0.15 + 0.5 * ease_out(k)))).astype(np.int32)
    over = frame.copy()
    cv2.polylines(over, [pts], True, S.WHITE[::-1], 4, cv2.LINE_AA)
    cv2.addWeighted(over, a, frame, 1 - a, 0, frame)
    if text:
        c = pts.mean(axis=0).astype(int)
        img = panel(20 + int(font(20, True).getlength(text)), 40)
        ImageDraw.Draw(img).text((10, 6), text, font=font(20, True), fill=S.WHITE)
        paste(frame, img, (int(c[0]) - img.width // 2, int(c[1]) - 80), min(1.0, 2 * a))


# ---- main ---------------------------------------------------------------------
def render(match, start, duration, preview, out):
    cfg = yaml.safe_load((ROOT / 'config/matches.yaml').read_text())[f'ShuttleSet:{match}']
    events = build_events(match, cfg)
    video = Video(ROOT / cfg['video'])
    H = meters_to_video(f'ShuttleSet:{match}', cfg['scale'])
    to_m = pixel_to_meters(f'ShuttleSet:{match}')
    flips = dict(zip(['far', 'near'], prediction_flips(cfg.get('zone_convention'))))
    fps = video.fps
    size = (960, 540) if preview else (1920, 1080)
    out.parent.mkdir(parents=True, exist_ok=True)
    ff = subprocess.Popen(['ffmpeg', '-v', 'error', '-y', '-f', 'rawvideo', '-pix_fmt', 'bgr24', '-s', f'{size[0]}x{size[1]}',
                           '-r', str(fps), '-i', '-', '-ss', str(start), '-t', str(duration), '-i', str(ROOT / cfg['video']),
                           '-map', '0:v', '-map', '1:a?', '-c:v', 'libx264', '-crf', '18', '-preset', 'veryfast' if preview else 'slow',
                           '-pix_fmt', 'yuv420p', '-c:a', 'aac', '-shortest', str(out)], stdin=subprocess.PIPE)
    video.cap.set(cv2.CAP_PROP_POS_FRAMES, round(start * fps))
    wide = 1.0
    for n in range(int(duration * fps)):
        ok, frame = video.cap.read()
        if not ok:
            break
        now = start + n / fps
        wide = float(np.clip(wide + (1 if is_wide(frame, H) else -1) / (S.FADE * fps), 0, 1))
        if wide > 0:
            # heatmap: flight of the predicted stroke
            for e in events:
                if e['t1'] - S.FADE <= now <= e['t2'] + S.FADE:
                    a = fade(now, e['t1'], e['t2']) * wide
                    if a > 0:
                        heat = heat_alpha(id(e), tuple(sorted(e['zones'].items())), e['land_half'], flips[e['land_half']], H.tobytes())
                        add = heat[:, :, None] * (S.HEAT_PEAK * a) * np.array(S.ACCENT[::-1], np.float32)
                        frame = np.clip(frame + add, 0, 255).astype(np.uint8)
                if e['t2'] <= now <= e['t2'] + S.RING_LIFE and not np.isnan(e['landing'][0]):
                    ring(frame, apply(to_m, [e['landing']])[0], H, now - e['t2'], e['reason'])
            # card: reveal hold wins over the next prediction
            rev = next((e for e in events if e['t1'] <= now < e['t1'] + S.REVEAL_HOLD), None)
            if rev:
                paste(frame, card(rev, now, True), S.CARD_XY, fade(now, rev['t0'], rev['t1'] + S.REVEAL_HOLD) * wide)
            else:
                cur = next((e for e in events if e['t0'] <= now < e['t1']), None)
                if cur:
                    shown = dict(cur, t0=cur['t0'] + S.REVEAL_HOLD)  # bars start once the previous reveal clears
                    paste(frame, card(shown, now, False), S.CARD_XY, fade(now, shown['t0'], cur['t1'] + S.REVEAL_HOLD) * wide)
            done = [e for e in events if e['t1'] <= now]
            img = counter(sum(e['hit'] for e in done), len(done))
            paste(frame, img, (S.COUNTER_XY[0] - img.width, S.COUNTER_XY[1]), wide)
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
    ap.add_argument('--out', type=Path)
    a = ap.parse_args()
    out = a.out or ROOT / f'outputs/videos/match{a.match}_{a.start:.0f}{"_preview" if a.preview else ""}.mp4'
    render(a.match, a.start, a.duration, a.preview, out)


if __name__ == '__main__':
    main()
