# Tensor records

NavMax never reads NAVSIM's metric cache during scoring. A metric cache is an xz-compressed pickle of nuPlan and Shapely objects, about 10 MB per scene decompressed, and unpacking it costs more than scoring. Each scene is instead converted once into a record: `<dir>/<token>.pt`, holding a `navmax.v4_cache.V4SceneCache`. A `tokens.pt` index is written last and marks the build as complete.

| Field | Content |
|---|---|
| `token`, `log_name`, `frame_type`, `start_time` | Identity of the scene, and the frame pairing used for EC. |
| `initial_state`, `initial_time_us` | Ego state array (11 values) and timestamp. |
| `pdm_requested_states` | PDM-Closed reference proposal, 41 requested states (EP normaliser). |
| `human_relative_poses` | Logged human trajectory, 8 poses (human penalty filter). |
| `drivable_area_map` | Map polygons packed edge by edge, with ring, component and polygon indices (`_PackedPolygonMap`). |
| `map_polygon_indices` | Lane, drivable, intersection and on-route polygon subsets. |
| `centerline` | Route centre line, used for progress. |
| `packed_observation` | Logged observation over 41 steps: exact polygon vertices, Shapely centroids, validity, token ids, red-light lanes, and agent attributes. Ragged (`RaggedPackedObservation`) in training records, dense (`PackedObservation`) in evaluation records. |
| `packed_history_states` | Ego history, used for history comfort. |
| `observation_token_names`, `agent_track_*`, `ego_origin` | Training records only: logged-agent tracks (metadata; no score reads them). |
| `model_features` | Empty (`{}`). |

**Building.** Records are built by `tools/build_records.py` (training layout) or `tools/build_eval_cache.py` (evaluation layout). The conversion is lossless and both layouts score identically. Building runs on the CPU, one process per worker, and is resumable: existing records are skipped, and each record is published with an atomic rename.

**Size.** Navtrain (about 103k scenes) takes about 150 GiB in the ragged layout. A dense padded layout would take about 1.1 TiB.

**Reading.** Read records with `navmax.records.load_record`, or with any NavMax reader:

| Reader | Use |
|---|---|
| `PackedSceneReader` | Disk, with an LRU cache. |
| `ResidentReader` | All scenes on the GPU, with map band tables prebuilt. |
| `HybridReader` | Resident scenes plus disk for the rest. |

`load_record` also maps the class paths of records written by the original research code (see the README, "Record compatibility").
