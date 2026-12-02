"""Person masks per source frame (YOLOv8n-seg, CPU), cached so a re-render never re-runs segmentation.

Masks are stored at 960x540 (uint8 0/1) in outputs/cache/ (gitignored: derived from broadcast frames).
"""
from pathlib import Path
import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / 'outputs/cache'
WEIGHTS = CACHE / 'yolov8n-seg.pt'
SIZE = (960, 540)


def person_masks(video, first, count, tag):
    """uint8 (count, 540, 960) person masks for source frames first..first+count-1 of an open tools.align.Video."""
    path = CACHE / f'people_{tag}_{first}_{count}.npz'
    if path.exists():
        return np.load(path)['masks']
    from ultralytics import YOLO  # heavy import, only when the cache is cold
    CACHE.mkdir(parents=True, exist_ok=True)
    model = YOLO(str(WEIGHTS))
    video.cap.set(cv2.CAP_PROP_POS_FRAMES, first)
    out = np.zeros((count, SIZE[1], SIZE[0]), np.uint8)
    for n in range(count):
        ok, frame = video.cap.read()
        if not ok:
            break
        # imgsz 1280: players are small in the wide shot
        r = model.predict(frame, classes=[0], imgsz=1280, retina_masks=True, verbose=False, device='cpu')[0]
        if r.masks is not None:
            m = r.masks.data.cpu().numpy().max(axis=0)
            out[n] = cv2.resize(m.astype(np.uint8), SIZE, interpolation=cv2.INTER_NEAREST)
    np.savez_compressed(path, masks=out)
    return out


def soft_cutout(mask_small, size=(1920, 1080), grow=6, feather=2.5):
    """1 where the floor may glow, 0 over people: mask upscaled, grown a few px and feathered."""
    m = cv2.resize(mask_small, size, interpolation=cv2.INTER_LINEAR).astype(np.float32)
    m = cv2.dilate(m, np.ones((2 * grow + 1, 2 * grow + 1), np.uint8))
    return 1 - np.clip(cv2.GaussianBlur(m, (0, 0), feather), 0, 1)
