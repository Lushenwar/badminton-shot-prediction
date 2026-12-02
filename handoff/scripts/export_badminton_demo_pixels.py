from pathlib import Path
import sys
sys.path.insert(0, 'badminton-shot-prediction')
from src.data import prepare

root = Path('badminton-shot-prediction')
data, split, _ = prepare(Path('shuttle-source'))
columns = ['match_id','set_num','rally','ball_round','time','frame_num','hit_x','hit_y','landing_x','landing_y','player_location_x','player_location_y','opponent_location_x','opponent_location_y']
data[data.partition.eq('demo')][columns].to_csv(root/'outputs/demo_predictions/demo_pixel_coordinates.csv', index=False)
print('Exported raw screen coordinates for demo matches only:', split['demo'])
