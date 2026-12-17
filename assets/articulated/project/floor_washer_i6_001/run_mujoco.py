#!/usr/bin/env python3
"""Inspect and drive the floor washer with the mouse in the native MuJoCo viewer."""

from __future__ import annotations

import tempfile
from pathlib import Path

import mujoco
from mujoco import viewer


ASSET_DIR = Path(__file__).resolve().parent
MJCF_PATH = ASSET_DIR / "physics" / "floor_washer_i6_001.xml"


def load_standalone_model() -> mujoco.MjModel:
    """Add a temporary ground; the original MJCF stays embeddable in other scenes."""
    xml = MJCF_PATH.read_text(encoding="utf-8")
    ground = (
        '<geom name="viewer_ground" type="plane" pos="0 0 0" '
        'size="0 0 0.1" rgba="0.20 0.22 0.24 1" friction="0.8 0.02 0.002"/>'
    )
    xml = xml.replace("<worldbody>", f"<worldbody>\n    {ground}", 1)

    # meshdir resolves relative to the XML file, so the temporary file lives in the physics asset folder.
    with tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", suffix=".xml", prefix=".mujoco_viewer_", dir=MJCF_PATH.parent
    ) as temp_xml:
        temp_xml.write(xml)
        temp_xml.flush()
        return mujoco.MjModel.from_xml_path(temp_xml.name)


def main() -> None:
    model = load_standalone_model()
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)

    floorhead_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "floorhead")
    handle_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "main_body")
    steering_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "steering_yaw")
    if min(floorhead_id, handle_id, steering_id) < 0:
        raise RuntimeError("MJCF lacks the washer body, handle or steering joint")

    print("Floor washer loaded in the native MuJoCo viewer.")
    print("Double-click the handle to select main_body; Ctrl+Shift+right-drag to push/pull it along the floor.")
    print("Ctrl+left-drag rotates the handle to steer via steering_yaw; F1 shows all mouse controls.")
    print("Starting the standard MuJoCo Simulate UI (physics picking, pause, camera and control panel available).")
    viewer.launch(model, data, show_left_ui=True, show_right_ui=True)


if __name__ == "__main__":
    main()
