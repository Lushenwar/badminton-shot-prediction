"""Verify the locally cloned badminton handoff using a separate CPU venv."""
import asyncio
import json
import subprocess
from pathlib import Path

import qualia

ROOT = Path(__file__).resolve().parent
CLONE = ROOT / "badminton-cpu-handoff-clone"
SOURCE = ROOT / "shuttle-source"
PYTHON = "/home/user/badminton-handoff-venv/bin/python"
TASK_ID = "T-8160917aad1d"


def run(command):
    result = subprocess.run(command, cwd=ROOT, text=True, capture_output=True)
    print(f"$ {' '.join(map(str, command))}\n{result.stdout}{result.stderr}", flush=True)
    return result


async def main():
    revision = run(["git", "-C", str(CLONE), "rev-parse", "HEAD"])
    clone_local = revision.returncode == 0 and revision.stdout.strip() == "c3aa2ade5db431aee75e24738a93098427fb5bac"
    versions = run([PYTHON, "-m", "pip", "check"])
    package_check = run([PYTHON, "-c", "import importlib.metadata as m; from pathlib import Path; lines=Path('badminton-cpu-handoff-clone/requirements.txt').read_text().splitlines(); [(print(line, m.version(line.split('==')[0])), (_ for _ in ()).throw(AssertionError(line)) if m.version(line.split('==')[0]).split('+')[0] != line.split('==')[1] else None) for line in lines if line.strip()]"])
    pinned_requirements_installed = versions.returncode == 0 and package_check.returncode == 0
    replay = run([PYTHON, str(ROOT / "verify_badminton_handoff.py"), "--repo", str(CLONE), "--source", str(SOURCE)])
    replay_passed = replay.returncode == 0 and "Verified 3 CPU ensemble checkpoints" in replay.stdout
    ensemble_loaded = replay_passed
    split = json.loads((CLONE / "data/splits.json").read_text())
    record_count = sum(len(json.loads((CLONE / "outputs/demo_predictions" / (match.replace(':', '_') + '.json')).read_text())) for match in split['demo'])
    tested_predictions = min(9, record_count) if replay_passed else 0
    records = [{"clone_local": clone_local, "pinned_requirements_installed": pinned_requirements_installed, "ensemble_loaded": ensemble_loaded, "replay_passed": replay_passed, "tested_predictions": tested_predictions}]
    table = qualia.table("badminton-fresh-cpu-verification", title="Fresh local CPU handoff verification")
    receipt = await table.write(records, row_ids=[TASK_ID])
    await table.flush()
    print("Verification:", records, "receipt:", receipt, flush=True)


if __name__ == "__main__":
    asyncio.run(main())
