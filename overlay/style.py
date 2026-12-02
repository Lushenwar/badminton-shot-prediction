"""Every visual constant for the overlay, styled after the BWF broadcast score bug.
Coordinates are in 1920x1080 output pixels."""
from pathlib import Path

FONT = str(Path(__file__).resolve().parents[1] / 'assets/fonts/RobotoCondensed-VF.ttf')  # variable weight, tabular digits
BOLD, BLACK = 700, 800       # two weights only

# colours (RGB)
HEADER_BG = (0x1C, 0x1C, 0x1C)
YELLOW = (0xF5, 0xE2, 0x00)
WHITE = (255, 255, 255)
TALLY = (0x9A, 0x9A, 0x9A)
ROW_BG = (0xE4, 0xE4, 0xE4)
ROW_FILL = (0xCE, 0xCE, 0xCE)
TEXT = (0x11, 0x11, 0x11)
BOX = (0x3C, 0x3C, 0x3C)
GREEN = (0x2E, 0xAA, 0x50)
MISS = (0x8A, 0x8A, 0x8A)
SEPARATOR = (0xFF, 0xFF, 0xFF)

# card: directly under the score bug (bug measured at x 300-655, y 64-127; rows ~31 px)
CARD_X, CARD_Y, CARD_W = 300, 134, 355
HEADER_H = 34
EDGE_W = 4                   # yellow left edge of the header
ROW_H = 31
SEP = 2                      # white separator between rows, as in the bug
BOX_W = 58                   # percentage box
MARK = 21                    # result square
HEADER_SIZE = 19
ROW_SIZE = 20

# court glow: one soft ellipse across the court width at the predicted depth band
GLOW = (0xFF, 0xF3, 0xA0)    # warm white-yellow, screen-blended
GLOW_PEAK = 0.65
GLOW_SIGMA_X = 1.6           # m across the court
GLOW_SIGMA_D = 0.75          # m along the court
LEAN_SHIFT = 1.5             # m sideways per unit of (P_right - P_left)
LEAN_NARROW = 0.3            # glow is up to 30% narrower when the lean is strong
DEPTH_CENTER = {'FRONT': 1.16, 'MID': 3.96, 'BACK': 6.15}  # m from the net: middle of each fitted row

SPEED = 0.75                 # whole clip, for the demo

# motion (seconds)
TWEEN = 0.2                  # bars, numbers, labels and glow move to the next prediction
RESULT_HOLD = 0.35           # the result stays this long after the hit before the card updates
MARK_IN = 0.1
WIDE_FADE = 0.2              # glow fades out during replays/close-ups
