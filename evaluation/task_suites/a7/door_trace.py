"""Measure the door and handle contacts of the actual B4 replay."""
import math

from scipy.spatial.transform import Rotation


class DoorTrace:
    def __init__(self, scene, hinge, geometry):
        self.scene = scene
        self.hinge = hinge
        self.door = scene.body_index("refrigerator/upper_door")
        self.hand = {i for i, label in enumerate(scene.labels) if "/g1/right_hand" in label}
        if not self.hand:
            raise ValueError("B4 scene is missing the right hand")
        self.shape_labels = list(getattr(scene.model, "shape_label", None) or scene.model.shape_key)
        self.handle = {i for i, label in enumerate(self.shape_labels) if geometry["tag"] in label}
        if not self.handle:
            raise ValueError(f"B4 scene is missing handle collision shapes for {geometry['tag']}")
        self.lower, self.upper = geometry["usable_z_m"]
        if self.upper <= self.lower:
            raise ValueError("Expected the usable B4 handle interval from bottom to top")
        self.peak_deg = self.door_deg()
        self.first_door_contact = self.first_handle_contact = None
        self.low_handle_periods = 0

    def door_deg(self):
        return abs(math.degrees(self.scene.joint_q(self.hinge)))

    def record(self, snapshot, elapsed_s):
        angle = self.door_deg()
        self.peak_deg = max(self.peak_deg, angle)
        contacts = []
        for index, pair in enumerate(snapshot.pairs):
            if pair.body_a == self.door and pair.body_b in self.hand:
                shape, hand, points = pair.shape_a, pair.body_b, snapshot.points_a_local_m
            elif pair.body_b == self.door and pair.body_a in self.hand:
                shape, hand, points = pair.shape_b, pair.body_a, snapshot.points_b_local_m
            else:
                continue
            if self.first_door_contact is None:
                self.first_door_contact = elapsed_s
            if shape not in self.handle:
                continue
            if self.first_handle_contact is None:
                self.first_handle_contact = elapsed_s
            if points is None:
                raise RuntimeError("Native B4 handle contact is missing its contact point")
            pose = self.scene.body_q()[self.door]
            world = pose[:3] + Rotation.from_quat(pose[3:]).apply(points[index])
            fraction = float((world[2] - self.lower) / (self.upper - self.lower))
            contacts.append(dict(shape=self.shape_labels[shape], link=self.scene.labels[hand],
                                 point_world_m=world.tolist(), fraction_from_bottom=fraction))
        self.low_handle_periods += any(.2 <= c["fraction_from_bottom"] <= .3 for c in contacts)
        return dict(door_deg=angle, right_handle_contacts=contacts)

    def summary(self):
        return dict(peak_door_deg=self.peak_deg, end_door_deg=self.door_deg(),
                    first_right_door_contact_s=self.first_door_contact,
                    first_right_handle_contact_s=self.first_handle_contact,
                    periods_with_low_contact=self.low_handle_periods)
