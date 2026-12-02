"""Court geometry: dataset homographies, court meters <-> video pixels, zone polygons.

Court frame (meters): x across the court 0..6.10 (camera-left to camera-right),
y along it 0..13.40 (far baseline to near baseline); net at y = 6.70.
The dataset's homography maps annotation pixels to a plane where the doubles
corners sit at (25,150)-(325,810): 300 x 660 units for 6.10 x 13.40 m.
"""
import json
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
W, L, NET = 6.10, 13.40, 6.70
# dataset plane -> meters
_U2M = np.array([[W / 300, 0, -25 * W / 300], [0, L / 660, -150 * L / 660], [0, 0, 1]])


def dataset_homography(match_id, path=ROOT / 'data/demo_homographies.csv'):
    """3x3, annotation pixels -> dataset court units."""
    h = pd.read_csv(path)
    row = h[h.id == int(str(match_id).split(':')[-1])].iloc[0]
    return np.array(json.loads(row.homography_matrix))


def pixel_to_meters(match_id):
    """annotation pixels -> court meters"""
    return _U2M @ dataset_homography(match_id)


def meters_to_video(match_id, scale):
    """court meters -> video pixels, scale = (sx, sy) from config/matches.yaml"""
    H = np.diag([scale[0], scale[1], 1.0]) @ np.linalg.inv(pixel_to_meters(match_id))
    return H / H[2, 2]


def apply(H, pts):
    pts = np.asarray(pts, float)
    p = np.c_[pts, np.ones(len(pts))] @ H.T
    return p[:, :2] / p[:, 2:]


def court_lines():
    """Painted lines as meter segments: doubles court with singles sidelines and service lines."""
    s = 0.46                    # singles sideline inset
    ss = 1.98                   # short service line from the net
    ld = 0.76                   # doubles long service line from the baseline
    seg = [((0, 0), (W, 0)), ((0, L), (W, L)), ((0, 0), (0, L)), ((W, 0), (W, L)),
           ((s, 0), (s, L)), ((W - s, 0), (W - s, L)), ((0, NET), (W, NET)),
           ((0, NET - ss), (W, NET - ss)), ((0, NET + ss), (W, NET + ss)),
           ((0, ld), (W, ld)), ((0, L - ld), (W, L - ld)),
           ((W / 2, 0), (W / 2, NET - ss)), ((W / 2, NET + ss), (W / 2, L))]
    return seg


# ---- zones -----------------------------------------------------------------
# Fitted on all 44 ShuttleSet matches (~106k projected landing/player points, 99% agreement).
# Layout in a half-court frame: u = lateral meters as seen from the camera on the FAR half,
# d = depth from the net. Code 1 is the front-left cell in that frame.
COLS = (0.46, 1.60, 4.59, W - 0.46)        # singles sidelines and the two fitted column edges
ROWS = (0.0, 2.32, 5.60, NET)              # net, fitted row edges, baseline (depth from net)
OUT = 0.9                                  # display depth of the out-of-court ring
_GRID = [[1, 7, 2], [5, 8, 6], [3, 9, 4]]  # rows front->back, cols left->right
FLIP = {1: 2, 2: 1, 5: 6, 6: 5, 3: 4, 4: 3, 10: 16, 16: 10, 11: 15, 15: 11, 12: 14, 14: 12}


def _zone_cells():
    cells = {}
    for r in range(3):
        for c in range(3):
            cells[_GRID[r][c]] = (COLS[c], COLS[c + 1], ROWS[r], ROWS[r + 1])
    for code, (d0, d1) in zip([16, 15, 14], [(0, ROWS[1]), (ROWS[1], ROWS[2]), (ROWS[2], NET + OUT)]):
        cells[code] = (COLS[0] - OUT, COLS[0], d0, d1)
    for code, (d0, d1) in zip([10, 11, 12], [(0, ROWS[1]), (ROWS[1], ROWS[2]), (ROWS[2], NET + OUT)]):
        cells[code] = (COLS[3], COLS[3] + OUT, d0, d1)
    cells[13] = (COLS[0], COLS[3], NET, NET + OUT)
    return cells


def zone_polygons(half, flip=False):
    """{code: 4x2 polygon in court meters} for the 'far' or 'near' half.
    flip mirrors left/right within that half."""
    out = {}
    for code, (u0, u1, d0, d1) in _zone_cells().items():
        quad = np.array([(u0, d0), (u1, d0), (u1, d1), (u0, d1)])
        u, d = quad[:, 0], quad[:, 1]
        x = W - u if flip else u
        y = NET - d if half == 'far' else NET + d
        out[code] = np.c_[x, y]
    return out


def zone_of(xm, ym, flip_far=False, flip_near=False):
    """Code for a point in court meters (inverse of zone_polygons). For checks."""
    half = 'far' if ym < NET else 'near'
    flip = flip_far if half == 'far' else flip_near
    for code, poly in zone_polygons(half, flip).items():
        if poly[:, 0].min() <= xm <= poly[:, 0].max() and poly[:, 1].min() <= ym <= poly[:, 1].max():
            return code
    return 0


def label_convention(match_id, pixels):
    """How this match's annotators numbered the near half: 'camera_fixed' (code 1 camera-left on
    both halves; ShuttleSet ids 9-20) or 'mirrored' (near half flipped; the other ids).
    pixels: rows with landing_x, landing_y, landing_area in annotation pixels."""
    k = pixels.dropna(subset=['landing_x', 'landing_area'])
    p = apply(pixel_to_meters(match_id), k[['landing_x', 'landing_y']].values)
    near, a = p[:, 1] >= NET, k.landing_area.astype(int).values
    left = np.isin(a, [1, 5, 3]) & near
    return 'camera_fixed' if np.mean(p[left, 0] < W / 2) > 0.5 else 'mirrored'


def prediction_flips(convention):
    """(flip_far, flip_near) for drawing the MODEL's predicted codes.
    Trained mostly on 'mirrored' matches, the ensemble's codes in a 'camera_fixed' match line up
    with the mirrored labels on both halves. Chosen on validation match ShuttleSet:15 (zone NLL
    2.10 mirrored vs 2.19 as labeled); 'mirrored' test/val matches favour as labeled."""
    return (True, True) if convention == 'camera_fixed' else (False, True)


def label_flips(convention):
    """(flip_far, flip_near) for drawing the DATASET's own landing_area labels."""
    return (False, False) if convention == 'camera_fixed' else (False, True)


# ---- camera cuts -------------------------------------------------------------
def line_score(frame, H_m2v, step=0.25):
    """Fraction of points sampled along the painted lines that look like white paint.
    Wide shot ~0.6-0.9, replays/close-ups ~0-0.2."""
    pts = []
    for (x0, y0), (x1, y1) in court_lines():
        n = max(2, int(np.hypot(x1 - x0, y1 - y0) / step))
        pts.append(np.c_[np.linspace(x0, x1, n), np.linspace(y0, y1, n)])
    px = np.round(apply(H_m2v, np.vstack(pts))).astype(int)
    h, w = frame.shape[:2]
    r = 7  # px to the "court" beside the line
    ok = (px[:, 0] >= r) & (px[:, 0] < w - r) & (px[:, 1] >= r) & (px[:, 1] < h - r)
    if ok.mean() < 0.5:
        return 0.0
    px = px[ok]
    lum = frame.astype(np.int16).mean(axis=2)
    # brightest of a 3x3 neighbourhood absorbs 1px homography error
    on = np.max([lum[px[:, 1] + dy, px[:, 0] + dx] for dy in (-1, 0, 1) for dx in (-1, 0, 1)], axis=0)
    # darkest of the 4 offsets is the one perpendicular to the line, i.e. the court surface
    off = np.min([lum[px[:, 1] + dy, px[:, 0] + dx] for dx, dy in ((r, 0), (-r, 0), (0, r), (0, -r))], axis=0)
    return float(np.mean(on - off > 25))


WIDE_THRESHOLD = 0.35  # ponytail: one global cut-off; per-match calibration if a venue's lines read dim


def is_wide(frame, H_m2v):
    return line_score(frame, H_m2v) >= WIDE_THRESHOLD


if __name__ == '__main__':
    # self-check: polygons and zone_of agree; flips are involutions
    for half in ('far', 'near'):
        for code, poly in zone_polygons(half).items():
            assert zone_of(*poly.mean(axis=0)) == code, (half, code)
    assert all(FLIP[FLIP[k]] == k for k in FLIP)
    print('court.py ok')
