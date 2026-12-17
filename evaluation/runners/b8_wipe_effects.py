"""Measured-contact visual effects for the B8 rigid wiping tool.

This prototype changes a display shell and a virtual stain mask only. It never
writes physics state, commands, colliders or contact parameters.
"""
import numpy as np
from scipy.spatial.transform import Rotation

from virtual_table_wipe import SurfaceStain, smooth


def rounded_box(half, radius, grid):
    """Derived render skin; registered box dimensions remain the physical authority."""
    half = np.asarray(half, float)
    points, faces = [], []
    for axis in range(3):
        other = [i for i in range(3) if i != axis]
        for sign in (-1, 1):
            offset = len(points)
            for u in np.linspace(-1, 1, grid+1):
                for v in np.linspace(-1, 1, grid+1):
                    p = np.zeros(3)
                    p[axis], p[other[0]], p[other[1]] = sign*half[axis], u*half[other[0]], v*half[other[1]]
                    core = np.clip(p, -half+radius, half-radius)
                    delta = p-core
                    points.append(core+radius*delta/np.linalg.norm(delta))
            for u in range(grid):
                for v in range(grid):
                    a = offset+u*(grid+1)+v
                    face = [a,a+grid+1,a+grid+2,a+1]
                    q = np.asarray(points)[face]
                    if np.cross(q[1]-q[0],q[2]-q[0])[axis]*sign<0:
                        face.reverse()
                    faces.append(face)
    return np.asarray(points), np.asarray(faces, dtype=np.int32)


def held(contacts):
    return bool(contacts.get('thumb') and any(d in contacts.get('fingers',[]) for d in ('index','middle')))


class MeasuredWipe:
    def __init__(self, config, top, table_rotation):
        self.config = config
        self.stain = SurfaceStain(config)
        self.top = np.asarray(top, float)
        self.table_rotation = np.asarray(table_rotation, float)
        self.half = np.asarray(config['tool_size_m'])/2
        penetration = float(config.get('table_skin_penetration_m',0.))
        self.skin_floor_m = -penetration if penetration>0 else config['table_skin_clearance_m']
        self.rest, self.faces = rounded_box(self.half*np.asarray(config['visual_scale']),
                                           config['corner_radius_m'], config['mesh_face_grid'])
        self.filtered = self.rest.copy()
        self.initial_opacity = float(self.stain.opacity.sum())
        self.swept = np.zeros_like(self.stain.opacity, dtype=bool)
        self.periods = self.cleaning_periods = self.loaded_support_periods = 0
        self.maximum_opacity_increase = 0.0
        self.maximum_unloaded_change = 0.0
        self.maximum_grip_displacement = 0.0
        self.maximum_compression_fraction = 0.0
        self.maximum_skin_penetration_m = 0.0

    def update(self, row, dt):
        cfg = self.config
        pose = np.asarray(row['object_pose_world_xyz_xyzw'])
        center, rotation = pose[:3], Rotation.from_quat(pose[3:]).as_matrix()
        contacts = row['tool_native_contacts']
        table_contacts = [c for c in contacts if cfg['table'] in c['other_body'].split('/')
                          and c['linear_force_magnitude_n']>0]
        hand_contacts = [c for c in contacts if f'/g1/{cfg["hand"]}_hand_' in c['other_body']
                         and c['linear_force_magnitude_n']>0]
        load = sum(c['linear_force_magnitude_n'] for c in table_contacts)
        grip = held(row['loaded_hand_object_contacts'])
        self.periods += 1
        self.loaded_support_periods += bool(load)
        before = self.stain.opacity.copy()
        cleaning = load>0 and grip and row['stage'] in cfg['cleaning_stages']
        footprint = np.zeros_like(before)
        if cleaning:
            # Project the measured collider's bottom face onto the table plane.
            r = self.table_rotation.T@rotation
            bottom = self.table_rotation.T@(center-rotation[:,2]*self.half[2]-self.top)
            bottom[:2] -= cfg['patch_center_in_table_m']
            projected = r[:2,:2]
            if abs(np.linalg.det(projected))>1e-9:
                inverse = np.linalg.inv(projected)
                dx, dy = self.stain.x-bottom[0], self.stain.y-bottom[1]
                u, v = inverse[0,0]*dx+inverse[0,1]*dy, inverse[1,0]*dx+inverse[1,1]*dy
                edge = np.minimum(self.half[0]-np.abs(u), self.half[1]-np.abs(v))
                footprint = smooth(edge/cfg['edge_feather_m'])
                self.swept |= footprint>0
                self.stain.opacity *= np.exp(-cfg['removal_rate_per_s']*dt*footprint)
                self.stain.opacity[(footprint>0)&(self.stain.opacity<cfg['opacity_cutoff'])] = 0
                self.cleaning_periods += 1
        increase = float(np.max(self.stain.opacity-before))
        self.maximum_opacity_increase = max(self.maximum_opacity_increase,increase)
        if not cleaning:
            self.maximum_unloaded_change = max(self.maximum_unloaded_change,float(np.max(abs(self.stain.opacity-before))))

        vertices = self.rest.copy()
        indent_by_face = np.zeros((3,2,len(vertices)))
        for contact in hand_contacts:
            point = np.asarray(contact['tool_point_body_local_m'])-[0,0,self.half[2]]
            axis = int(np.argmax(np.abs(point/self.half)))
            normal = np.zeros(3)
            normal[axis] = 1 if point[axis]>=0 else -1
            force = contact['linear_force_magnitude_n']
            strength = force/(force+cfg['grip_force_scale_n'])
            distance = np.linalg.norm(self.rest-point,axis=1)
            shell_depth = self.half[axis]*(cfg['visual_scale'][axis]-1)
            indentation = min(cfg['grip_indent_max_m'],shell_depth)*strength*np.exp(-.5*(distance/cfg['grip_indent_radius_m'])**2)
            face = 1 if normal[axis]>0 else 0
            indent_by_face[axis,face] = np.maximum(indent_by_face[axis,face],indentation)
        for axis in range(3):
            vertices[:,axis] += indent_by_face[axis,0]-indent_by_face[axis,1]
        self.maximum_grip_displacement = max(self.maximum_grip_displacement,
            float(np.linalg.norm(vertices-self.rest,axis=1).max()))
        world = vertices@rotation.T+center
        table = (world-self.top)@self.table_rotation
        # The lower display skin may enter the tabletop by the configured amount.
        # This cosmetic plane never qualifies contact or clears stains; native loaded contacts do that.
        table[:,2] = np.maximum(table[:,2],self.skin_floor_m)
        compression = cfg['press_compression_max_fraction']*load/(load+cfg['press_force_scale_n'])
        self.maximum_compression_fraction = max(self.maximum_compression_fraction,compression)
        if load>0:
            base, span = table[:,2].min(), np.ptp(table[:,2])
            physical_height = float(np.abs(self.table_rotation[:,2]@rotation)@(2*self.half))
            factor = max(physical_height,span*(1-compression))/max(span,1e-9)
            factor = min(1.0,factor)
            table[:,2] = base+(table[:,2]-base)*factor
            table[:,:2] = table[:,:2].mean(0)+(table[:,:2]-table[:,:2].mean(0))*(1+.08*compression)
        target = (table@self.table_rotation.T+self.top-center)@rotation
        alpha = 1-np.exp(-dt/cfg['recovery_tau_s'])
        self.filtered += alpha*(target-self.filtered)
        displayed_world = self.filtered@rotation.T+center
        height = (displayed_world-self.top)@self.table_rotation[:,2]
        displayed_world += np.maximum(self.skin_floor_m-height,0)[:,None]*self.table_rotation[:,2]
        minimum_gap = float(np.min((displayed_world-self.top)@self.table_rotation[:,2]))
        self.maximum_skin_penetration_m = max(self.maximum_skin_penetration_m,-minimum_gap)
        # Output is in the registered body-origin frame, whose origin is at the box bottom.
        displayed = (displayed_world-center)@rotation+[0,0,self.half[2]]
        return displayed, dict(table_load_magnitude_n=load,loaded_opposing_grip=grip,cleaning=bool(cleaning),
            minimum_skin_table_gap_m=minimum_gap,
            hand_contact_count=len(hand_contacts),remaining_opacity_fraction=float(self.stain.opacity.sum())/self.initial_opacity,
            skin_height_table_normal_m=float(np.ptp((displayed_world-self.top)@self.table_rotation[:,2])),
            face_table_angle_deg=float(np.degrees(np.arccos(np.clip(abs(self.table_rotation[:,2]@rotation[:,2]),0,1)))),
            edge_table_angle_deg=float(np.degrees(np.arccos(np.clip(abs(rotation[:,0]@self.table_rotation[:,0])/
                max(np.linalg.norm((self.table_rotation.T@rotation[:,0])[:2]),1e-12),0,1)))))

    def summary(self):
        outside = ~self.swept
        return dict(periods=self.periods,cleaning_periods=self.cleaning_periods,
            loaded_support_periods=self.loaded_support_periods,
            removed_opacity_fraction=1-float(self.stain.opacity.sum())/self.initial_opacity,
            maximum_opacity_increase=self.maximum_opacity_increase,
            maximum_unloaded_or_ineligible_change=self.maximum_unloaded_change,
            maximum_change_outside_loaded_sweep=float(np.max(abs(self.stain.opacity-self.stain.initial)[outside])),
            maximum_contact_indentation_m=self.maximum_grip_displacement,
            maximum_requested_shell_compression_fraction=self.maximum_compression_fraction,
            maximum_visual_table_penetration_m=self.maximum_skin_penetration_m,
            actual_soft_body=False,physics_geometry_changed=False)
