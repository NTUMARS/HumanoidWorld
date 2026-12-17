"""Use the existing LeRobot modalities for B4's shared action interface."""
from __future__ import annotations

import numpy as np

from .policy_action import ACTION_SIZE, TOKEN_SIZE

ACTION_LAYOUT = b"sonic_dfx6_command_v1"
LAYOUT_METADATA_KEY = b"humanoid.policy_action_layout"
ACTION_FIELDS = (
    ("action.motion_token", TOKEN_SIZE, "float64"),
    ("teleop.inspire_left_hand_cmd", 6, "float32"),
    ("teleop.inspire_right_hand_cmd", 6, "float32"),
)


class ActionJournal:
    """Keep one action row per observation frame from the source used by the executor."""

    def __init__(self):
        self._rows = []

    def append(self, frame, row):
        if frame != len(self._rows):
            raise ValueError(f"Expected policy frame {len(self._rows)}, got {frame}")
        self._rows.append(row.copy())

    def training_columns(self, frames):
        if not self._rows or not np.array_equal(frames, np.arange(len(self._rows))):
            raise ValueError("Episode rows must match the frames consumed by the executor")
        actions = np.stack(self._rows)
        columns, offset = {}, 0
        for key, width, dtype in ACTION_FIELDS:
            columns[key] = actions[:, offset:offset + width].astype(dtype, copy=False)
            offset += width
        return columns


def read_episode_actions(path):
    """Read the same three columns that supply B4's training action."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    table = pq.read_table(path, columns=["frame_index", *(key for key, *_ in ACTION_FIELDS)])
    layout = (table.schema.metadata or {}).get(LAYOUT_METADATA_KEY)
    if layout != ACTION_LAYOUT:
        raise ValueError(f"Expected B4 action layout {ACTION_LAYOUT!r}, got {layout!r}")
    indices = table["frame_index"].to_numpy()
    if not table.num_rows or not np.array_equal(indices, np.arange(table.num_rows)):
        raise ValueError("Expected one complete episode with contiguous, zero-based frame indices")

    columns = []
    for key, width, dtype in ACTION_FIELDS:
        column = table[key].combine_chunks()
        if column.type != pa.list_(pa.from_numpy_dtype(dtype), width) or column.null_count:
            raise ValueError(f"Expected nonnull {width}-wide {dtype} rows for {key}")
        values = column.flatten()
        if values.null_count:
            raise ValueError(f"Null action values in {key}")
        columns.append(values.to_numpy().reshape(-1, width))
    actions = np.column_stack(columns).astype(np.float32)
    if actions.shape != (table.num_rows, ACTION_SIZE) or not np.isfinite(actions).all():
        raise ValueError("Action data must be a finite 64+6+6 array")
    return actions


def write_checked_episode(path, frames, journal, applied_targets, body_names):
    """Export policy inputs and audit targets aligned to the same action rows."""
    import pyarrow.parquet as pq
    from humanoid_newton.collect.lerobot_export import (
        EefFk, build_episode, first_complete_frame, load_schema, write_episode_parquet,
    )

    if first_complete_frame(frames) != 0:
        raise ValueError("The exporter must begin at the stable-start frame")
    schema = load_schema()
    features = schema["features"]
    fk = EefFk(schema["eef_fk"], features["observation.state"]["names"])
    arrays, _ = build_episode(frames, schema, fk, episode_index=0, index_offset=0, task_index=0)
    state = np.column_stack((arrays["observation.state"], arrays["observation.projected_gravity"]))
    np.testing.assert_array_equal(state.astype(np.float32), np.stack([f["policy_state44"] for f in frames]))

    # The observation callback can see the previous control tick. Use the journal
    # for these labels so frame zero describes the first task action. The policy
    # runtime interpolates the commanded hand targets in these columns.
    training_columns = journal.training_columns(arrays["frame_index"])
    arrays.update(training_columns)

    # action.wbc documents the DDS position targets and interpolated DFX
    # command at the first acknowledged tick of this frame. The frame callback
    # runs before that tick and may still hold the preceding neutral command.
    layout = schema["state_layout"]
    if list(body_names) != layout["body_actuated_joints"]:
        raise ValueError("The logged DDS joint order differs from the export schema")
    if sorted(applied_targets) != arrays["frame_index"].tolist():
        raise ValueError("Expected acknowledged controls for every export frame")
    names = features["action.wbc"]["names"]
    for group in ("body_actuated_joints", "left_hand", "right_hand"):
        columns = [names.index(name) for name in layout[group]]
        values = np.stack([applied_targets[i][group] for i in arrays["frame_index"]])
        if values.shape != (len(frames), len(columns)) or not np.isfinite(values).all():
            raise ValueError(f"Invalid acknowledged control targets for {group}")
        arrays["action.wbc"][:, columns] = values

    temporary = path.with_suffix(".tmp.parquet")
    try:
        write_episode_parquet(temporary, arrays, features)
        table = pq.read_table(temporary)
        wbc = table["action.wbc"].combine_chunks().flatten().to_numpy().reshape(len(frames), -1)
        np.testing.assert_array_equal(wbc, arrays["action.wbc"].astype(wbc.dtype))
        metadata = dict(table.schema.metadata or {})
        metadata[LAYOUT_METADATA_KEY] = ACTION_LAYOUT
        pq.write_table(table.replace_schema_metadata(metadata), temporary)
        expected = np.column_stack(list(training_columns.values())).astype(np.float32)
        np.testing.assert_array_equal(read_episode_actions(temporary), expected)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)
