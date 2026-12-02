"""Verify the dataset's court homography against the downloaded video, and the zone layout.

    python tools/court_check.py --match 13

Writes to outputs/alignment/ (gitignored, contains broadcast frames):
  match<N>_lines.jpg   court lines from the dataset homography drawn on a wide frame
  match<N>_zones.jpg   landing points coloured by landing_area + warped zone polygons
  match<N>_cuts.jpg    rally-start frames with their line score (green = wide, red = cut)
and stores zone_convention in config/matches.yaml.
Fallback if the lines don't sit on the paint: tools/court_click.py (not built; only needed then).
"""
import argparse
import colorsys
import sys
from pathlib import Path
import cv2
import numpy as np
import pandas as pd
import yaml
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from overlay.court import (apply, court_lines, label_convention, label_flips, line_score, meters_to_video,
                           zone_polygons, WIDE_THRESHOLD)
from tools.align import CONFIG, OUT, Video, load_strokes

FONT = ImageFont.load_default(size=28)


def colours(n=16):
    return {i + 1: tuple(int(c * 255) for c in colorsys.hsv_to_rgb(i / n, 0.85, 1.0))[::-1] for i in range(n)}


def draw_lines(img, H, colour=(255, 0, 255), t=2):
    for a, b in court_lines():
        p = np.round(apply(H, [a, b])).astype(int)
        cv2.line(img, tuple(p[0]), tuple(p[1]), colour, t, cv2.LINE_AA)


def label(img, items):
    """items: [(text, (x, y), bgr)] drawn with Pillow."""
    pil = Image.fromarray(img[:, :, ::-1])
    d = ImageDraw.Draw(pil)
    for text, xy, c in items:
        d.text(xy, text, fill=c[::-1], font=FONT, anchor='mm', stroke_width=3, stroke_fill=(0, 0, 0))
    return np.asarray(pil)[:, :, ::-1].copy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--match', type=int, required=True)
    a = ap.parse_args()
    key = f'ShuttleSet:{a.match}'
    cfg = yaml.safe_load(CONFIG.read_text())
    m = cfg[key]
    video = Video(ROOT / m['video'])
    strokes = load_strokes(a.match)
    H = meters_to_video(key, m['scale'])
    t = lambda frame_num: frame_num / m['annotation_fps'] + m['offset']

    # camera cuts: score every rally's first stroke
    firsts = strokes.groupby(['set_num', 'rally']).head(1)
    scores = [(r.frame_num, line_score(video.at(t(r.frame_num)), H)) for r in firsts.itertuples()]
    s = np.array([x[1] for x in scores])
    print(f'line score at rally starts: wide(>= {WIDE_THRESHOLD}) {np.mean(s >= WIDE_THRESHOLD):.0%}, '
          f'quantiles {np.round(np.quantile(s, [0, .1, .25, .5, .9]), 2).tolist()}')
    order = np.argsort(s)
    picks = list(order[:4]) + list(order[len(order) // 2 - 2:len(order) // 2 + 2]) + [order[-1]]
    tiles = []
    for i in picks:
        img = video.at(t(scores[i][0]))
        ok = scores[i][1] >= WIDE_THRESHOLD
        draw_lines(img, H, (0, 200, 0) if ok else (0, 0, 255), 3)
        img = label(img, [(f'{scores[i][1]:.2f}', (120, 60), (255, 255, 255))])
        tiles.append(cv2.resize(img, (640, 360), interpolation=cv2.INTER_AREA))
    cv2.imwrite(str(OUT / f'match{a.match}_cuts.jpg'), np.vstack([np.hstack(tiles[r:r + 3]) for r in (0, 3, 6)]))

    # lines on the widest rally-start frame
    wide = video.at(t(scores[order[-1]][0]))
    img = wide.copy()
    draw_lines(img, H)
    cv2.imwrite(str(OUT / f'match{a.match}_lines.jpg'), img)

    # zones vs labelled landing points
    conv = label_convention(key, strokes)
    flips = dict(zip(['far', 'near'], label_flips(conv)))
    col = colours()
    img = (wide * 0.45).astype(np.uint8)
    draw_lines(img, H, (90, 90, 90), 1)
    texts = []
    for half in ('far', 'near'):
        for code, poly in zone_polygons(half, flips[half]).items():
            p = np.round(apply(H, poly)).astype(np.int32)
            cv2.polylines(img, [p], True, col[code], 2, cv2.LINE_AA)
            texts.append((str(code), tuple(p.mean(axis=0)), col[code]))
    k = strokes.dropna(subset=['landing_x', 'landing_area'])  # landing_area merged in load_strokes
    for r in k.itertuples():
        x, y = r.landing_x * m['scale'][0], r.landing_y * m['scale'][1]
        cv2.circle(img, (int(x), int(y)), 4, col[int(r.landing_area)], -1, cv2.LINE_AA)
    cv2.imwrite(str(OUT / f'match{a.match}_zones.jpg'), label(img, texts))

    m['zone_convention'] = conv
    CONFIG.write_text(yaml.safe_dump(cfg, sort_keys=False))
    print(f'zone_convention: {conv}; wrote match{a.match}_lines/zones/cuts.jpg')


if __name__ == '__main__':
    main()
