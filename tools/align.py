"""Align dataset frame numbers to a downloaded broadcast video.

    python tools/align.py --match 13                      # interactive: nudge offset, 's' saves
    python tools/align.py --match 13 --offset 0.2 --save  # headless: write config + images
    python tools/align.py --match 13 --check              # 9-frame landing-dot contact sheet

video_time = frame_num / annotation_fps + offset.  Keys in the window:
  , .  -/+ 1 frame    [ ]  -/+ 0.5 s    - =  -/+ 5 s    s  save    q  quit
"""
import argparse
import json
import re
import sys
from pathlib import Path
import cv2
import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
CONFIG = ROOT / 'config/matches.yaml'
PIXELS = ROOT / 'outputs/demo_predictions/demo_pixel_coordinates.csv'
OUT = ROOT / 'outputs/alignment'
# ponytail: assumed, not recorded in the dataset; the corner pixels in data/demo_homographies.csv
# fit a 1280x720 frame. The --check sheet is what confirms it.
ANNOTATION_RES = (1280, 720)
TILE = (640, 360)


def raw_labels(match):
    """landing_area / lose_reason / getpoint_player per stroke, from the raw ShuttleSet set CSVs."""
    meta = {d['match_id']: d for d in json.loads((ROOT / 'data/splits.json').read_text())['demo_metadata']}
    folder = ROOT / 'data/raw/shuttle-source/ShuttleSet/set' / meta[f'ShuttleSet:{match}']['folder']
    sets = [pd.read_csv(f).assign(set_num=int(re.findall(r'\d+', f.stem)[0])) for f in sorted(folder.glob('set*.csv'))]
    raw = pd.concat(sets)[['set_num', 'rally', 'ball_round', 'landing_area', 'lose_reason', 'getpoint_player']]
    return raw.astype({'rally': int, 'ball_round': float})


def load_strokes(match):
    p = pd.read_csv(PIXELS)
    p = p[p.match_id == f'ShuttleSet:{match}'].astype({'rally': int})
    p = p.merge(raw_labels(match), on=['set_num', 'rally', 'ball_round'], how='left', validate='one_to_one')
    p = p.sort_values(['set_num', 'rally', 'ball_round']).reset_index(drop=True)
    bad = p.groupby(['set_num', 'rally']).frame_num.transform(lambda s: (s.diff() <= 0).any())
    return p[~bad].reset_index(drop=True)


def annotation_fps(p):
    """Fit frame_num against the second-resolution `time` column: frames per second of the annotators' copy."""
    h, m, s = (p.time.str.split(':', expand=True).astype(int)[i] for i in range(3))
    return round(float(np.polyfit(h * 3600 + m * 60 + s, p.frame_num, 1)[0]), 3)


class Video:
    def __init__(self, path):
        self.cap = cv2.VideoCapture(str(path))
        if not self.cap.isOpened():
            raise SystemExit(f'Cannot open {path}')
        self.fps = self.cap.get(cv2.CAP_PROP_FPS)
        self.size = (int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))

    def at(self, seconds):
        self.cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, round(seconds * self.fps)))
        ok, frame = self.cap.read()
        return frame if ok else np.zeros((self.size[1], self.size[0], 3), np.uint8)


def dot(img, x, y, scale, color, r=10):
    if pd.notna(x) and pd.notna(y):
        c = (int(x * scale[0]), int(y * scale[1]))
        cv2.circle(img, c, r, color, 3, cv2.LINE_AA)
        cv2.circle(img, c, 3, color, -1, cv2.LINE_AA)


def wide_starts(video, strokes, firsts, fps, offset, scale, match, n=3):
    """First strokes of n rallies, spread over the match, whose frame shows the wide camera."""
    from overlay.court import is_wide, meters_to_video
    H = meters_to_video(f'ShuttleSet:{match}', scale)
    picks = []
    for start in np.linspace(0, len(firsts), n, endpoint=False, dtype=int):
        for i in firsts[start:]:
            if i not in picks and is_wide(video.at(strokes.frame_num[i] / fps + offset), H):
                picks.append(i)
                break
    return picks


def strip(video, strokes, rows, fps, offset, scale):
    """First stroke of each rally: player position (white) should be the server at contact."""
    tiles = []
    for _, s in strokes.loc[rows].iterrows():
        img = video.at(s.frame_num / fps + offset)
        dot(img, s.player_location_x, s.player_location_y, scale, (255, 255, 255))
        dot(img, s.opponent_location_x, s.opponent_location_y, scale, (160, 160, 160))
        tiles.append(cv2.resize(img, TILE, interpolation=cv2.INTER_AREA))
    return np.hstack(tiles)


def contact_sheet(video, strokes, fps, offset, scale, n=9):
    """Landing point of stroke t (cyan) at the hit frame of stroke t+1, i.e. where the shuttle got to.
    Player positions at that frame in white/grey."""
    nxt = strokes.groupby(['set_num', 'rally']).shift(-1)
    ok = nxt.frame_num.notna() & strokes.landing_x.notna()
    picks = strokes[ok].index[np.linspace(0, ok.sum() - 1, n, dtype=int)]
    tiles = []
    for i in picks:
        s, t = strokes.loc[i], nxt.loc[i]
        img = video.at(t.frame_num / fps + offset)
        dot(img, s.landing_x, s.landing_y, scale, (255, 255, 0), 14)
        dot(img, t.player_location_x, t.player_location_y, scale, (255, 255, 255))
        dot(img, t.opponent_location_x, t.opponent_location_y, scale, (160, 160, 160))
        tiles.append(cv2.resize(img, TILE, interpolation=cv2.INTER_AREA))
    return np.vstack([np.hstack(tiles[r:r + 3]) for r in range(0, n, 3)])


def save(match, video_path, video, fps, offset, scale):
    cfg = yaml.safe_load(CONFIG.read_text()) if CONFIG.exists() else {}
    cfg.setdefault(f'ShuttleSet:{match}', {}).update({
        'video': Path(video_path).as_posix(), 'offset': round(offset, 3), 'fps': video.fps,
        'resolution': list(video.size), 'annotation_fps': fps, 'annotation_resolution': list(ANNOTATION_RES),
        'scale': [round(scale[0], 6), round(scale[1], 6)]})  # merge: keep zone_convention etc.
    CONFIG.parent.mkdir(exist_ok=True)
    CONFIG.write_text(yaml.safe_dump(cfg, sort_keys=False))
    print(f'Saved {CONFIG.relative_to(ROOT)}: offset={offset:.3f}s')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--match', type=int, required=True)
    ap.add_argument('--video', help='default videos/match<N>.mp4')
    ap.add_argument('--offset', type=float, help='seconds; default: saved value or 0')
    ap.add_argument('--rallies', type=int, nargs=3, help='rally indices to show; default: 3 spread-out rallies that open on the wide camera')
    ap.add_argument('--save', action='store_true', help='headless: save config and strip image')
    ap.add_argument('--check', action='store_true', help='write the 9-frame landing contact sheet')
    a = ap.parse_args()

    video_path = a.video or f'videos/match{a.match}.mp4'
    video = Video(ROOT / video_path)
    strokes = load_strokes(a.match)
    fps = annotation_fps(strokes)
    scale = (video.size[0] / ANNOTATION_RES[0], video.size[1] / ANNOTATION_RES[1])
    saved = (yaml.safe_load(CONFIG.read_text()) or {}).get(f'ShuttleSet:{a.match}', {}) if CONFIG.exists() else {}
    offset = a.offset if a.offset is not None else saved.get('offset', 0.0)
    firsts = strokes.groupby(['set_num', 'rally']).head(1).index
    rows = [firsts[min(i, len(firsts) - 1)] for i in a.rallies] if a.rallies else wide_starts(video, strokes, firsts, fps, offset, scale, a.match)
    print(f'video {video.size} @ {video.fps}fps | annotation fps {fps} | scale {scale[0]:.3f}')
    OUT.mkdir(parents=True, exist_ok=True)

    if a.check:
        path = OUT / f'match{a.match}_contact_sheet.jpg'
        cv2.imwrite(str(path), contact_sheet(video, strokes, fps, offset, scale))
        print('Wrote', path.relative_to(ROOT))
        return
    if a.save:
        cv2.imwrite(str(OUT / f'match{a.match}_strip.jpg'), strip(video, strokes, rows, fps, offset, scale))
        save(a.match, video_path, video, fps, offset, scale)
        return

    steps = {ord(','): -1 / video.fps, ord('.'): 1 / video.fps, ord('['): -0.5, ord(']'): 0.5, ord('-'): -5, ord('='): 5}
    while True:
        cv2.imshow('align', strip(video, strokes, rows, fps, offset, scale))
        cv2.setWindowTitle('align', f'match {a.match}  offset {offset:+.3f}s   , . frame  [ ] 0.5s  - = 5s  s save  q quit')
        key = cv2.waitKey(0) & 0xFF
        if key == ord('q'):
            break
        if key == ord('s'):
            save(a.match, video_path, video, fps, offset, scale)
        offset += steps.get(key, 0)
    cv2.destroyAllWindows()


if __name__ == '__main__':
    main()
