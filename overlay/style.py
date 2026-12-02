"""Every visual constant for the overlay. Coordinates are in 1920x1080 output pixels."""
FONT_REGULAR = 'C:/Windows/Fonts/segoeui.ttf'   # ponytail: draft font; swap to Inter TTF for the polish pass
FONT_BOLD = 'C:/Windows/Fonts/segoeuib.ttf'

WHITE = (255, 255, 255)
ACCENT = (34, 211, 238)      # cyan: everything the AI says
GREEN = (74, 222, 128)
RED = (248, 113, 113)
AMBER = (251, 191, 36)
PANEL = (10, 12, 16, 178)    # near-black, ~70% opacity
BORDER = (255, 255, 255, 40)
RADIUS = 14

SAFE = 0.05                  # title-safe margin
CARD_XY = (96, 640)          # bottom-left; score bug lives top-left
CARD_W = 470
COUNTER_XY = (1824, 54)      # top-right anchor (right edge)

FADE = 0.2                   # s, every element in/out
BAR_ANIM = 0.25              # s, bars grow in (ease-out)
REVEAL_HOLD = 0.35           # s, card stays on the revealed shot before the next prediction
RING_LIFE = 0.6              # s
END_REVEAL_DELAY = 0.8       # s after the final hit, for rally-ending landings
HEAT_PEAK = 0.55             # max additive opacity of the hottest zone
HEAT_BLUR = 0.35             # m, feathering of zone edges
END_CHIP_MIN = 0.30          # show "Rally ends" chip above this probability
RANDOM_GUESS = '~11%'        # 9 shot classes

LOSE_REASON = {'出界': 'OUT', '對手落地致勝': 'WINNER', '掛網': 'INTO THE NET', '未過網': "DIDN'T CROSS THE NET"}
