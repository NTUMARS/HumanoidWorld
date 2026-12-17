"""Session-scoped pose proposals, applied only through a full runtime restart."""
import json
from pathlib import Path

from humanoid_newton.runtime.scene_pose_config import with_pose


def prepare_pose_request(packet, *, scene, generation, lifecycle, benchmark=False):
    """Validate without mutating physics, configuration, or lifecycle on failure."""
    if not isinstance(packet, dict) or not isinstance(packet.get('id'), str) or not packet['id']:
        raise ValueError('Pose request requires a nonempty request ID')
    if type(packet.get('scene_generation')) is not int or packet['scene_generation'] != generation:
        raise ValueError('Stale or invalid scene generation')
    if packet.get('scene') != scene['id']:
        raise ValueError('Pose request targets a different scene')
    if benchmark or lifecycle.phase not in ('preview', 'awaiting_choice'):
        raise ValueError('Pose editing requires an unevaluated, non-recording preview')
    if lifecycle.capture.pending is not None or lifecycle.capture.recording:
        raise ValueError('Recording must finish before editing')
    candidate = with_pose(scene, packet.get('object'), packet.get('position_m', []),
                          packet.get('rotation_deg', []))
    if not lifecycle.prepare('restore'):
        raise ValueError('Scene lifecycle cannot prepare an edited scene')
    return candidate


class PoseRequestInbox:
    """The physics owner polls an explicit per-session mailbox, never global discovery."""

    def __init__(self, mailbox):
        self.mailbox = Path(mailbox)
        try:
            self.seen = json.loads((self.mailbox / 'pose_reply.json').read_text()).get('id')
        except (FileNotFoundError, json.JSONDecodeError):
            self.seen = None

    def poll(self, **context):
        try:
            packet = json.loads((self.mailbox / 'pose_request.json').read_text())
        except (FileNotFoundError, json.JSONDecodeError):
            return None
        request_id = packet.get('id') if isinstance(packet, dict) else None
        if request_id == self.seen:
            return None
        self.seen = request_id
        try:
            candidate = prepare_pose_request(packet, **context)
            reply = dict(id=request_id, status='accepted_for_restart',
                         scene_generation=context['generation'])
        except (ValueError, TypeError, KeyError) as exc:
            candidate = None
            reply = dict(id=request_id, status='rejected', error=str(exc))
        temporary = self.mailbox / 'pose_reply.tmp'
        temporary.write_text(json.dumps(reply))
        temporary.replace(self.mailbox / 'pose_reply.json')
        return candidate
