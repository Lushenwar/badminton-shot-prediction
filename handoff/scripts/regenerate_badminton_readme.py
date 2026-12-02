import asyncio
import json
from pathlib import Path
import sys
import qualia
sys.path.insert(0, 'badminton-shot-prediction')
from src.handoff import write_readme

async def main():
    root = Path('badminton-shot-prediction')
    rows = (await qualia.table('badminton-area-evaluation').read())['rows']
    split = json.loads((root/'data/splits.json').read_text())
    write_readme(rows, split, root/'outputs')
    print('README written from recorded held-out comparison.')

asyncio.run(main())
