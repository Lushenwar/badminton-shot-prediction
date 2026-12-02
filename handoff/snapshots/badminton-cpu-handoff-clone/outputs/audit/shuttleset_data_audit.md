# ShuttleSet data audit: Phase 1a

This audit reads the raw `set{1,2,3}.csv` files listed in each release's `match.csv`, from [CoachAI-Projects](https://github.com/wywyWang/CoachAI-Projects) at commit `45517f7d4cb936b03f3eabf939cc7959d39226fe`. A row is an annotated stroke. A rally is identified by dataset, match ID, set number and rally number. Match IDs are release-specific. Every expected set file was found; there were no additional files named `set*.csv`. [Coverage table](dataset_coverage.csv)

## Size and overlap

| Release | Matches | Sets | Rallies | Stroke rows | Player names |
| --- | ---: | ---: | ---: | ---: | ---: |
| ShuttleSet | 44 | 104 | 3,683 | 36,484 | 27 |
| ShuttleSet22 | 58 | 140 | 4,944 | 52,356 | 35 |

These are raw rows, not the cleaned/filtered benchmark populations in the READMEs. Eight match folders are present in both releases, with all 6,901 rows identical across their 30 raw columns. Retaining the ShuttleSet copy of each shared folder leaves **94 distinct match folders, 7,888 rallies, 81,939 stroke rows and 43 distinct raw player names**. Names have not been manually reconciled. Some duplicate stroke keys remain. [Shared-match comparison](shared_match_comparison.csv)

**Split implication:** assign the same physical match to one partition across both releases, including demo matches. Do not split each release independently.

## Top 20 players

Counts use the deduplicated match-folder population above. `A` maps to the match winner and `B` to the loser, as documented; these are raw name strings and have not been normalized. [All players](player_stroke_counts.csv)

| Player | Strokes |
| --- | ---: |
| Viktor AXELSEN | 7,998 |
| CHOU Tien Chen | 5,435 |
| An Se Young | 4,969 |
| Kento MOMOTA | 4,443 |
| LEE Zii Jia | 4,219 |
| CHEN Yufei | 4,106 |
| NG Ka Long Angus | 3,302 |
| Anders ANTONSEN | 3,212 |
| Jonatan CHRISTIE | 3,112 |
| Akane YAMAGUCHI | 3,099 |
| Anthony Sinisuka GINTING | 2,623 |
| Carolina MARIN | 2,556 |
| HE Bingjiao | 2,512 |
| Ratchanok INTANON | 1,855 |
| PUSARLA V. Sindhu | 1,847 |
| Lakshya SEN | 1,728 |
| Kunlavut VITIDSARN | 1,714 |
| Kodai NARAOKA | 1,685 |
| SHI Yuqi | 1,535 |
| Pornpawee CHOCHUWONG | 1,446 |

## Raw shot types

Counts below are per release and therefore include the eight shared matches in each column. `未知球種` means unknown shot type and is present even though the README lists 18 translated types. The README's passive-drop spelling `過渡切球` differs from the observed `過度切球`; translation and grouping require review. [Raw counts](shot_type_counts.csv)

| Raw label | ShuttleSet | ShuttleSet22 |
| --- | ---: | ---: |
| 切球 | 2,144 | 3,942 |
| 勾球 | 1,371 | 877 |
| 小平球 | 68 | 26 |
| 平球 | 700 | 794 |
| 後場抽平球 | 473 | 783 |
| 挑球 | 5,331 | 8,831 |
| 推球 | 2,925 | 2,797 |
| 撲球 | 512 | 660 |
| 擋小球 | 3,620 | 5,628 |
| 放小球 | 6,290 | 9,262 |
| 未知球種 | 1,407 | 1,078 |
| 殺球 | 2,586 | 4,032 |
| 發短球 | 2,051 | 3,054 |
| 發長球 | 373 | 1,029 |
| 過度切球 | 1,356 | 1,087 |
| 長球 | 2,922 | 5,000 |
| 防守回抽 | 406 | 493 |
| 防守回挑 | 301 | 612 |
| 點扣 | 1,648 | 2,371 |

No mapping has been applied or approved during this phase.

## Coordinates

Raw stroke CSV positions are screen coordinates, not meters: the upstream preprocessing code explicitly projects them through the supplied homography. Ranges below are raw screen-coordinate units (pixels), across nonmissing values, without excluding outliers. [Complete ranges](coordinate_ranges.csv)

| Coordinate | ShuttleSet min–max | ShuttleSet22 min–max |
| --- | ---: | ---: |
| landing_x | 100–1,146 | 80–1,224 |
| landing_y | 232–703 | 135–700 |
| player_location_x | 231–979 | 266–953 |
| player_location_y | 243–692 | 141–684 |
| opponent_location_x | 339–1,015 | 327–982 |
| opponent_location_y | 239–691 | 133–706 |

The first ShuttleSet homography maps the supplied court corners approximately to `(25,150)`, `(325,150)`, `(25,810)`, `(325,810)`, a 300-by-660 **reference-coordinate** rectangle, not meters. The paper describes a 6.1 m × 13.4 m court, but this audit has not established a validated pixel-to-meter conversion or court orientation for every match. Some ShuttleSet22 metadata project lower corner labels in reverse left/right order; check corner labeling, transforms, and inverse round trips per match before any overlay. No measured homography denominator changes sign across the supplied corner points, but that check alone does not validate the transforms.

## Timing and video

Both `frame_num` and `time` exist with no nulls. The table counts consecutive non-increasing pairs after sorting each rally by `ball_round`; a rally may contribute multiple pairs. `time` is recorded to the second, so equal times can occur for distinct frames. Neither field is strictly increasing in every rally. [Timing checks](timing_checks.csv)

| Release | Field | Equal pairs | Decreasing pairs | Rallies with any non-increasing pair |
| --- | --- | ---: | ---: | ---: |
| ShuttleSet | frame_num | 205 | 35 | 203 |
| ShuttleSet | time | 5,890 | 30 | 2,671 |
| ShuttleSet22 | frame_num | 193 | 123 | 268 |
| ShuttleSet22 | time | 8,185 | 114 | 3,713 |

The [match-by-match video inventory](match_video_inventory.csv) lists the recorded URL, tournament, players, and whether the folder is shared. ShuttleSet has URLs for 43 of 44 matches; ID 12 has no URL. ShuttleSet22's `match.csv` has **no URL column**, although eight shared matches can be associated by exact folder name with the original release's metadata. URL presence is not a check that a video is still available, downloadable, correctly timed, or licensed for the planned demo. Verify candidate links and frame alignment before selecting demos.

## Missingness and other hazards

[All column-level missing counts](missing_values.csv) include event fields whose blanks can be structurally expected. Landing x/y are missing for 1,187/36,484 ShuttleSet rows (3.3%) and 882/52,356 ShuttleSet22 rows (1.7%). Player and opponent position x/y have 1.6–3.2% missing values. Landing height is missing for 6,318 original rows (17.3%) versus 357 extension rows (0.7%).

- `aroundhead` and `backhand` are only `1` or blank. A blank could be an implicit negative or missing annotation; the audit does not establish which. `landing_height` uses observed codes 1 and 2, although the README describes 1 and 0. Do not silently coerce these fields.
- Among the final recorded stroke per rally, point winner is missing for 174 of 3,683 original rallies and 104 of 4,944 extension rallies. A final recorded row is not automatically proof that an annotation is complete.
- Within each release, duplicate `(match, set, rally, ball_round)` keys involve four ShuttleSet rows and two ShuttleSet22 rows; ShuttleSet has one exact duplicate row. Resolve them before sequence building.
- The extension's upstream preprocessing script maps both `A` and `B` in `getpoint_player` to `winner`; do not reuse that line for point-winner statistics. Map B to the match loser only after validating the data convention.
- `landing_height` is a categorical net-height annotation, not a continuous height in meters. Both area fields, scores, ordering, and location columns exist; the `time` values are second-resolution strings.

## Reproduction

From the parent directory of this repository:

```bash
git clone https://github.com/wywyWang/CoachAI-Projects.git shuttle-source
cd shuttle-source
git checkout 45517f7d4cb936b03f3eabf939cc7959d39226fe
```

From the project repository, run `python src/audit_shuttleset.py --source ../shuttle-source` with pandas and NumPy installed. It recreates the CSVs in `outputs/audit/` without Qualia. The exploratory analysis also records additional checks in Qualia's knowledge graph. Raw data were not copied into this repository. The source repository carries an MIT license; rights to use individual broadcast videos require separate verification.
