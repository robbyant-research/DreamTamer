# Datasets and splits

Prepare local manifests with the [data preparation commands](../docs/setup.md#data-preparation). The release includes source identifiers and window coordinates. Obtain videos, actions and weights from their respective sources.

## Training data

| Backbone | Training data used by the reported policy | Paper validation |
|---|---|---|
| Genie Envisioner | AgiBotWorld, paired camera video and action windows. The Genie manifest has 6,994 training windows and a pool of 1,001 evaluation windows. Head, left wrist and right wrist; four observed frames. | Shared AgiBot short and long panels, 29 and 104 frames respectively. |
| DreamDojo AgiBot 2B | Gripper-corrected AgiBot split, 6,994 training windows before excluding four windows from episode `task_360_episode_672797`, giving 6,990 eligible windows. The evaluation pool has 1,001 windows. Head camera with recorded actions; 1–4 chunks during training. | Same source starts as Genie within each panel, with 13 and 49 native frames respectively. |
| Ctrl-World | DROID video latents aligned to measured Cartesian pose and gripper observations. The aligned metadata contains 60,325 training segment annotations and 2,602,928 training window entries. The validation annotation directory contains 1,218 segments. | 256 selected windows from 189 original video episodes, two external views and one wrist view, 57 frames at 5 Hz. |

## Paper validation

| Dataset | Cases | Seeds |
|---|---|---|
| AgiBot short | 1,000 | 12345678, 630697565, 1053810724, 290123862 |
| AgiBot long | 750 | Same four seeds |
| DROID | 256 | 42, 123, 456, 789 |

Each AgiBot panel spans 33 tasks and 132 physical episodes. DROID covers 189 video episodes. All policies share recorded histories and physical trajectories. The training recipes validate on 64 cases × 4 seeds and save checkpoints every 50 optimizer updates.

## Released manifests

| Manifest | Video coordinates | Evaluation |
|---|---|---|
| `genie.jsonl` | Task and physical AgiBot episode, 29 consecutive frames | Four observed frames followed by 25 predictions, three cameras |
| `dreamdojo.jsonl` | Same source coordinate system, every fourth frame | 13 frames for short evaluation. Long bounds describe a possible 49-frame window at that start. Use the long panel below for paper evaluation. |
| `ctrlworld.jsonl` | Original 15 Hz DROID episode, every third frame | Three cameras, 57 frames at 5 Hz across 14 interactions. |

The training pool is [train_ids.txt](train_ids.txt), and the evaluation pools match `genie.jsonl` / `dreamdojo.jsonl`. The training preparer checks for episode overlap.

Paper evaluation uses [short_ids.txt](short_ids.txt) and [long_ids.txt](long_ids.txt) for both AgiBot backbones. The short panel matches `genie.jsonl`. The long panel reuses 421 short starts and adds 329 different starts within the evaluation episodes. At each long start, read 104 consecutive frames for Genie or 49 frames at stride four for DreamDojo.

[agibot_beta.jsonl](agibot_beta.jsonl) maps 512 Beta episodes in these splits to relative shard paths, row offsets, timestamps and calibration paths. Supply the corresponding source data separately.

Frame indices are zero-based and stop-exclusive. Resolve `range(start_frame, stop_frame, frame_stride)` within the source episode. Alpha uses task/episode directories. Beta uses `source_reference` and `source_episode_index` to locate shard rows. DreamDojo reads the preceding stride for its initial action and clamps boundary indices.

## DROID alignment

For new training runs, follow the [public Ctrl-World preparation steps](../scripts/droid/README.md). The following alignment applies to the historical 256-window benchmark.

Pair the [video dataset](https://huggingface.co/datasets/cadene/droid_1.0.1/tree/56b622ac23335c2bb5909e1e3c72416033c65acf) with the [measured Cartesian pose dataset](https://huggingface.co/datasets/allenai/MolmoAct2-DROID-Dataset/tree/e44d3138c64cfeb1c24fbbce087b475fb1233728) using the recorded alignment. Prepare latents and annotations with the [DROID commands](../scripts/droid/README.md).

For example, the first case reads video episode 65373 at frames 285, 288, …, 453. Its aligned segment is `65373_frames63_186`, with anchor 38 in 5 Hz units. `measured_episode_id=2721` and `measured_frame_indices` locate the corresponding pose rows in LeRobot order. `dataset_index` retains the historical numeric case and seed key.

[protocol.json](protocol.json) records manifest hashes, counts, seeds and action bounds. The window format follows [CD-LAM’s data specification](https://github.com/yufanwei/CD-LAM/blob/5540960839b03b56f96f190e85a316aeeb071406/docs/DATA.md).
