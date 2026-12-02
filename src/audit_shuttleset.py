"""Reproduce the raw ShuttleSet Phase 1a CSV audit without Qualia.

Run from anywhere: python src/audit_shuttleset.py --source ../shuttle-source
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
RALLY_KEYS = ["dataset", "match_id", "set_num", "rally"]
COORDS = ["landing_x", "landing_y", "player_location_x", "player_location_y", "opponent_location_x", "opponent_location_y"]


def audit(source: Path, output: Path) -> None:
    roots = {"ShuttleSet": source / "ShuttleSet/set", "ShuttleSet22": source / "CoachAI-Challenge-IJCAI2023/ShuttleSet22/set"}
    metadata = {name: pd.read_csv(root / "match.csv") for name, root in roots.items()}
    parts = []
    for name, root in roots.items():
        for row in metadata[name].itertuples(index=False):
            for set_num in range(1, int(row.set) + 1):
                path = root / row.video / f"set{set_num}.csv"
                if not path.is_file():
                    raise FileNotFoundError(f"Expected annotated set is missing: {path}")
                part = pd.read_csv(path, low_memory=False)
                parts.append(part.assign(dataset=name, match_id=str(row.id), set_num=set_num, folder=row.video))
    strokes = pd.concat(parts, ignore_index=True)
    raw_columns = list(strokes.columns[:30])
    match_meta = pd.concat([m.assign(dataset=n, match_id=m.id.astype(str)) for n, m in metadata.items()], ignore_index=True)
    data = strokes.merge(match_meta[["dataset", "match_id", "winner", "loser"]], on=["dataset", "match_id"], validate="many_to_one")
    data["player_name"] = np.select([data.player.eq("A"), data.player.eq("B")], [data.winner, data.loser], default=None)
    overlap = sorted(set(metadata["ShuttleSet"].video) & set(metadata["ShuttleSet22"].video))
    unique = data[~(data.dataset.eq("ShuttleSet22") & data.folder.isin(overlap))]
    coverage = []
    for name, meta in metadata.items():
        sub = data[data.dataset.eq(name)]
        coverage.append({"dataset": name, "matches": int(sub.match_id.nunique()), "sets": int(sub[["match_id", "set_num"]].drop_duplicates().shape[0]), "rallies": int(sub[RALLY_KEYS].drop_duplicates().shape[0]), "stroke_rows": len(sub), "players_raw": int(sub.player_name.nunique()), "url_matches": int(meta.url.notna().sum()) if "url" in meta else 0})
    labels = data.groupby(["dataset", "type"], dropna=False).size().rename("count").reset_index()
    labels["type"] = labels["type"].fillna("<missing>").astype(str)
    missing = data.groupby("dataset")[raw_columns].apply(lambda frame: frame.isna().sum()).stack().rename("missing").reset_index().rename(columns={"level_1": "field"})
    missing["rows"] = missing.dataset.map(data.groupby("dataset").size()).astype(int)
    missing["percent"] = 100 * missing["missing"] / missing["rows"]
    coords = []
    for name in roots:
        sub = data[data.dataset.eq(name)]
        for column in COORDS:
            coords.append({"dataset": name, "field": column, "count": int(sub[column].count()), "minimum": float(sub[column].min()), "maximum": float(sub[column].max())})
    ordered = data.sort_values(RALLY_KEYS + ["ball_round"], kind="stable").copy()
    ordered["time_seconds"] = pd.to_timedelta(ordered.time, errors="coerce").dt.total_seconds()
    timing = []
    for name in roots:
        sub = ordered[ordered.dataset.eq(name)]
        for field in ["frame_num", "time_seconds"]:
            delta = sub.groupby(RALLY_KEYS, dropna=False)[field].diff()
            timing.append({"dataset": name, "field": field, "missing_rows": int(sub[field].isna().sum()), "equal_pairs": int(delta.eq(0).sum()), "decreasing_pairs": int(delta.lt(0).sum()), "rallies_with_nonincreasing_pair": int(sub.loc[delta.le(0), RALLY_KEYS].drop_duplicates().shape[0])})
    comparisons = []
    for folder in overlap:
        original = data[(data.dataset == "ShuttleSet") & (data.folder == folder)].sort_values(["set_num", "rally", "ball_round"]).reset_index(drop=True)
        extension = data[(data.dataset == "ShuttleSet22") & (data.folder == folder)].sort_values(["set_num", "rally", "ball_round"]).reset_index(drop=True)
        comparisons.append({"folder": folder, "rows_original": len(original), "rows_extension": len(extension), "same_values": bool(original[raw_columns].equals(extension[raw_columns]))})
    video = match_meta[["dataset", "id", "video", "tournament", "winner", "loser", "url"]].copy()
    video["url"] = video.url.fillna("")
    video["shared_folder"] = video.video.isin(overlap)
    outputs = {
        "dataset_coverage.csv": pd.DataFrame(coverage),
        "player_stroke_counts.csv": unique.player_name.value_counts().rename_axis("player").reset_index(name="strokes"),
        "shot_type_counts.csv": labels,
        "match_video_inventory.csv": video,
        "missing_values.csv": missing,
        "coordinate_ranges.csv": pd.DataFrame(coords),
        "timing_checks.csv": pd.DataFrame(timing),
        "shared_match_comparison.csv": pd.DataFrame(comparisons),
    }
    output.mkdir(parents=True, exist_ok=True)
    for filename, frame in outputs.items():
        frame.to_csv(output / filename, index=False)
        print(f"Wrote {len(frame)} rows to {output / filename}")
    print(f"Deduplicated: {unique[['dataset', 'match_id']].drop_duplicates().shape[0]} matches, "
          f"{unique[RALLY_KEYS].drop_duplicates().shape[0]} rallies, {len(unique)} stroke rows, "
          f"{unique.player_name.nunique()} raw player names")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=REPO.parent / "shuttle-source")
    parser.add_argument("--output", type=Path, default=REPO / "outputs/audit")
    args = parser.parse_args()
    audit(args.source, args.output)


if __name__ == "__main__":
    main()
