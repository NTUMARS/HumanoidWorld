"""Offline scene pose editing; never mutates a running physics session."""
import copy
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import tempfile
import uuid

from .project_catalog import REPO_ROOT, _inside, _read


def scene_source(scene_id, repo_root=REPO_ROOT):
    """Resolve an existing registered scene, not a caller-supplied output path."""
    root = Path(repo_root).resolve()
    index = _read(root / 'configs/index.json')
    path = _inside(root / 'configs', index['scenes'][scene_id])
    data = _read(path)
    if data.get('schema_version') != 1 or data.get('id') != scene_id:
        raise ValueError(f'Invalid scene identity: {scene_id}')
    return path


def with_pose(scene, instance, position_m, rotation_deg):
    """Return edited data in authored coordinates; no collision/balance claim.

    Supports robot roots and explicitly authored instance/articulated entries.
    Compiler-generated props or external layout furniture are not edited here.
    Euler angles are extrinsic XYZ degrees; legacy asset correction transforms
    remain the compiler's responsibility and must not be applied twice.
    """
    for values in (position_m, rotation_deg):
        if len(values) != 3 or any(type(x) not in (int, float)
                                  or not math.isfinite(x) for x in values):
            raise ValueError('Pose requires three finite numeric coordinates per vector')
    if any(abs(x) > 100 for x in position_m):
        raise ValueError('Position exceeds the supported 100 metre editing range')
    data = copy.deepcopy(scene)
    if instance == 'robot':
        if position_m[2] < .25:
            raise ValueError('Robot pelvis must be at least 0.25 metres above the origin')
        target = data.setdefault('robot_initial_pose', {})
        position_key = 'position'
    else:
        candidates = list(data.get('instances', []))
        if data.get('articulated'):
            candidates.append(data['articulated'])
        matches = [entry for entry in candidates if entry.get('name') == instance]
        if len(matches) != 1:
            raise ValueError(f'Expected one authored pose target: {instance}')
        target = matches[0]
        position_key = 'position_m'
    target.update({position_key: list(position_m), 'rotation_deg': list(rotation_deg)})
    return data


def save_scene_pose(scene_id, instance, position_m, rotation_deg, *,
                    expected_sha256, repo_root=REPO_ROOT):
    """Save atomically with optimistic version checking and an exact-byte backup.

    Writers using this function serialize via a per-source lock. Editors not
    using the lock must not write concurrently: the final content check reduces
    that race but cannot make unrelated external writers transactional.
    YAML comments/formatting are not round-tripped; the original backup is exact.
    """
    root = Path(repo_root).resolve()
    path = scene_source(scene_id, root)
    audit = root / 'results/scene_edits'
    audit.mkdir(parents=True, exist_ok=True)
    lock_id = hashlib.sha256(str(path).encode()).hexdigest()
    with (audit / (lock_id + '.lock')).open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        original = path.read_bytes()
        digest = hashlib.sha256(original).hexdigest()
        if digest != expected_sha256:
            raise ValueError('Scene changed since it was loaded; reload before saving')
        data = with_pose(_read(path), instance, position_m, rotation_deg)
        if path.suffix.lower() == '.json':
            rendered = json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + '\n'
        else:
            import yaml
            rendered = yaml.safe_dump(data, allow_unicode=True, sort_keys=False)
        backup = audit / (uuid.uuid4().hex + path.suffix)
        with backup.open('xb') as stream:
            stream.write(original)
            stream.flush()
            os.fsync(stream.fileno())
        fd, temporary = tempfile.mkstemp(prefix='.scene_pose_', dir=path.parent)
        try:
            with os.fdopen(fd, 'w', encoding='utf-8') as stream:
                os.fchmod(stream.fileno(), path.stat().st_mode & 0o777)
                stream.write(rendered)
                stream.flush()
                os.fsync(stream.fileno())
            if path.read_bytes() != original:
                raise ValueError('Scene changed during save; source was not replaced')
            os.replace(temporary, path)
        finally:
            if os.path.exists(temporary):
                os.unlink(temporary)
    return {'scene': str(path.relative_to(root)), 'backup': str(backup.relative_to(root)),
            'previous_sha256': digest,
            'sha256': hashlib.sha256(rendered.encode('utf-8')).hexdigest()}
