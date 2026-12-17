"""Stick-slip (ratchet) update of a driven one-DOF joint: a nail held in wood (hammer-and-nail task).

The joint carries a stiff position drive (the wood's elastic hold, ``ke`` N/m or N m/rad). Before every physics step
the drive target is moved along ``direction`` whenever the drive force exceeds ``slip_force``: the target follows the
joint so that the hold is exactly ``slip_force`` (plastic slip), and never moves back. A blow whose contact force
exceeds the threshold drives the joint on; gravity, a resting tool or a press below the threshold only deflect it
elastically by at most ``slip_force / ke``. MuJoCo's ``frictionloss`` was tried first and crept (soft friction: a 50 g
nail sank 20 mm in 2 s under its own weight at 2 ms steps). A mechanism model for task logic, not wood mechanics.
"""
from __future__ import annotations


def ratchet_target(q: float, target: float, ke: float, slip_force: float, direction: float = -1.0,
                   limit: float | None = None) -> float:
    """The new drive target: unchanged while the hold force ``ke * (target - q)`` against ``direction`` stays within
    ``slip_force``; otherwise moved so that it equals ``slip_force``, never past ``limit`` (the end of travel)."""
    force_against = ke * (target - q) * -direction      # positive while the joint is pushed along ``direction``
    if force_against <= slip_force:
        return target
    moved = q - direction * slip_force / ke
    if limit is not None:
        moved = max(moved, limit) if direction < 0 else min(moved, limit)
    return moved
