# EgoVerse Dataset Structure

This document summarizes how EgoVerse stores processed training data in the current codebase.

## Overview

The processed dataset is organized as:

- one SQL metadata table (`app.episodes`) for discovery and filtering
- one cloud object store bucket (`rldb`) for the actual processed episode data
- one local cache directory where matching episodes are downloaded before training

At training time, the code:

1. applies SQL filters against `app.episodes`
2. reads `zarr_processed_path` and `episode_hash`
3. downloads matching episode directories from R2/S3
4. opens each episode as a Zarr store
5. maps raw Zarr keys into model batch keys via `key_map` and `transform_list`

## Cloud And Local Layout

Each processed episode is stored independently. A typical local layout looks like:

```text
dataset_root/
  <episode_hash>/
    observations.images.front_img_1
    observations.images.right_wrist_img
    observations.images.left_wrist_img
    observations.state.ee_pose
    observations.state.joint_positions
    actions_cartesian
    actions_joints
    annotations
    zarr.json
```

Depending on the writer or workflow, the episode directory may also appear with a `.zarr` suffix:

```text
dataset_root/
  <episode_hash>.zarr/
```

In the codebase, each of these directories is treated as one episode-level Zarr group.

## Episode-Level Design

Each episode is self-contained:

- the full time-series data for that episode lives inside one Zarr store
- metadata for the episode is stored in Zarr attributes (`store.attrs`)
- training reads one episode at a time through `ZarrEpisode`, then wraps many episodes in `MultiDataset`

This design makes it easy to:

- upload episodes independently
- download only the filtered subset needed for training
- cache episodes locally without building a single giant monolithic dataset

## Metadata In `store.attrs`

Each episode Zarr store contains metadata in its attributes. The writer builds metadata with fields like:

```text
embodiment
total_frames
fps
task_name
task_description
features
```

Example shape:

```python
{
    "embodiment": "eva",
    "total_frames": 1234,
    "fps": 30,
    "task_name": "fold_clothes",
    "task_description": "...",
    "features": {...},
}
```

`total_frames` is the episode length used by the dataset reader.

## Feature Schema

The `features` field describes the schema of all stored arrays. Keys are flat Zarr paths such as:

- `observations.images.front_img_1`
- `observations.state.ee_pose`
- `actions_cartesian`
- `actions_joints`
- `annotations`

Each feature entry contains metadata such as:

- `dtype`
- `shape`
- `names`

Example numeric feature:

```python
"actions_cartesian": {
    "dtype": "float32",
    "shape": [14],
    "names": ["dim_0"],
}
```

Example image feature:

```python
"observations.images.front_img_1": {
    "dtype": "jpeg",
    "shape": [480, 640, 3],
    "names": ["height", "width", "channel"],
}
```

Example annotation feature:

```python
"annotations": {
    "dtype": "json",
    "shape": [n_annotations],
    "names": ["json"],
    "format": "annotation_v1",
}
```

## Stored Data Types

The dataset stores three main kinds of payloads.

### Numeric Arrays

These are regular dense arrays indexed by frame, such as:

- `observations.state.ee_pose`
- `observations.state.joint_positions`
- `actions_cartesian`
- `actions_joints`

Their leading dimension is time:

```text
(T, ...)
```

where `T = total_frames`.

### Images

Images are stored as JPEG-encoded variable-length bytes. The reader decodes them on access and converts them to channel-first floating point arrays in `[0, 1]`.

Typical image keys include:

- `observations.images.front_img_1`
- `observations.images.right_wrist_img`
- `observations.images.left_wrist_img`

### JSON Payloads

Structured objects such as language annotations are stored as JSON bytes and decoded on read.

The main example in the current codebase is:

- `annotations`

## Key Naming Convention

The underlying Zarr store uses flat key names rather than nested Python dicts. Keys are dot-separated strings, for example:

```text
observations.images.front_img_1
observations.state.ee_pose
actions_cartesian
```

The reader accesses them directly as Zarr arrays using these flat names.

## Training-Time Mapping

Training does not consume raw Zarr keys directly. Instead, each embodiment defines a `key_map` and a `transform_list`.

The flow is:

1. `key_map` selects which Zarr keys to read
2. optional `horizon` values request short temporal windows
3. `transform_list` applies embodiment-specific postprocessing
4. the result becomes the model batch

For example, a training config may map:

```python
"front_img_1" -> "observations.images.front_img_1"
"ee_pose" -> "observations.state.ee_pose"
"actions_cartesian" -> "actions_cartesian"
```

So there are two layers:

- storage keys: raw episode Zarr keys
- training keys: model-facing keys produced after mapping and transforms

## SQL Metadata Organization

The SQL side of the dataset is organized around a single metadata table:

```text
app.episodes
```

This table does not store the full training tensors. Instead, it stores one row per episode and acts as:

- the discovery index for all episodes
- the filtering layer used by training and download scripts
- the link between semantic metadata and cloud storage paths

In practice, you can think of the SQL table as the catalog, and the Zarr store as the payload.

### One Row Per Episode

Each row represents one episode. The key identifier is:

- `episode_hash`

The current codebase models this row shape in `TableRow`, with fields such as:

- `episode_hash`
- `operator`
- `lab`
- `task`
- `embodiment`
- `robot_name`
- `num_frames`
- `task_description`
- `scene`
- `objects`
- `processed_path`
- `zarr_processed_path`
- `zarr_mp4_path`
- `processing_error`
- `zarr_processing_error`
- `mp4_path`
- `is_deleted`
- `is_eval`
- `eval_score`
- `eval_success`

### Field Roles

The SQL columns roughly fall into these groups.

#### Identity And Labeling

These fields describe what the episode is:

- `episode_hash`
- `lab`
- `task`
- `embodiment`
- `robot_name`
- `operator`
- `scene`
- `objects`
- `task_description`

These are the fields most commonly used for dataset inspection and filtering.

#### Storage Paths

These fields point to artifacts stored in cloud object storage:

- `processed_path`
- `zarr_processed_path`
- `zarr_mp4_path`
- `mp4_path`

For training, the most important field is:

- `zarr_processed_path`

This is the path used to download the processed episode Zarr store.

#### Status And Quality Flags

These fields indicate whether the episode should be used and how it was processed:

- `is_deleted`
- `is_eval`
- `eval_score`
- `eval_success`
- `processing_error`
- `zarr_processing_error`

The current training and minimal query/download scripts typically treat a row as downloadable when:

- `is_deleted = false`
- `zarr_processed_path` is present and non-empty

### SQL To Storage Relationship

The relationship between SQL and cloud storage is:

```text
episode row
  -> episode_hash
  -> zarr_processed_path
  -> cloud episode directory
  -> local downloaded episode Zarr
```

This means SQL is the authoritative source for:

- which episodes exist
- what metadata they carry
- where their processed Zarr payload lives

It is not the source of the actual frame tensors, images, or action arrays. Those live in the episode Zarr store itself.

### Typical Query Pattern

The common query flow is:

1. connect to the database
2. read or query `app.episodes`
3. filter rows by exact-match metadata fields
4. keep only rows with valid `zarr_processed_path`
5. use those paths to download and open episode Zarr stores

Examples of common filters include:

```json
{"episode_hash": "2025-12-26-18-07-46-296000"}
```

```json
{"embodiment": "aria", "task": "fold_clothes"}
```

```json
{"lab": "mecka", "embodiment": "aria"}
```

## SQL Filtering Layer

The data is discovered through the `app.episodes` SQL table. Filters such as:

```json
{"episode_hash": "2025-12-26-18-07-46-296000"}
```

or:

```json
{"embodiment": "aria", "task": "fold_clothes"}
```

are applied to the episode table. The matching rows provide:

- `episode_hash`
- `zarr_processed_path`

These are then used to download the corresponding episode directories from cloud storage.

## Mental Model

The simplest mental model is:

```text
SQL row -> cloud episode path -> local episode Zarr -> key_map -> transforms -> training batch
```

Or, in slightly more detail:

```text
app.episodes
  -> filtered episode rows
  -> zarr_processed_path for each episode
  -> local cache download
  -> one Zarr store per episode
  -> one ZarrDataset per episode
  -> one MultiDataset for training
```

## Code References

Relevant implementation files:

- [`egomimic/rldb/zarr/zarr_dataset_multi.py`](/home/fjh/LatentWM/codebase/EgoVerse/egomimic/rldb/zarr/zarr_dataset_multi.py)
- [`egomimic/rldb/zarr/zarr_writer.py`](/home/fjh/LatentWM/codebase/EgoVerse/egomimic/rldb/zarr/zarr_writer.py)
- [`egomimic/hydra_configs/data/eva.yaml`](/home/fjh/LatentWM/codebase/EgoVerse/egomimic/hydra_configs/data/eva.yaml)
- [`training.md`](/home/fjh/LatentWM/codebase/EgoVerse/training.md)
