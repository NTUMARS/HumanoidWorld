"""Build registered physical A2 cup variants from the original project asset."""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def build():
    from pxr import Usd
    from humanoid_newton.assets.scaled_usd import bake_scaled_usd
    base = ROOT/'assets/objects/project/ceramic_tumbler_001'
    original = json.loads((base/'asset.json').read_text())
    source = ROOT/original['files']['newton_usd']
    index_path = ROOT/'assets/index.json'
    index = json.loads(index_path.read_text())
    for name, scale in [('s085', .85), ('s115', 1.15)]:
        folder = ROOT/'assets/objects/project'/f'ceramic_tumbler_001_{name}'
        folder.mkdir(parents=True, exist_ok=True)
        target = folder/'tumbler.usda'
        bake_scaled_usd(source, target, scale)
        stage = Usd.Stage.Open(str(target))
        for prim in stage.Traverse():
            for field in ('physics:mass', 'physics:diagonalInertia'):
                attr = prim.GetAttribute(field)
                if attr and attr.HasAuthoredValueOpinion():
                    # Shared geometry baking already scales inertia by s^2.
                    attr.Set(attr.Get()*scale**3)
        stage.GetRootLayer().Save()
        asset_id = f'object:project:ceramic_tumbler_001_{name}'
        record = dict(original, id=asset_id, files=dict(newton_usd=str(target.relative_to(ROOT))),
                      status='derived_evaluation_variant', provenance=dict(source=original['id'],
                      source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(), scale=scale,
                      mass_power=3, inertia_power=5, placement_anchor='bottom center'))
        record['physics'] = dict(original['physics'], mass_kg=original['physics']['mass_kg']*scale**3,
                                nominal_outer_size_m=[x*scale for x in original['physics']['nominal_outer_size_m']])
        (folder/'asset.json').write_text(json.dumps(record, indent=2)+'\n')
        index['assets'][asset_id] = str((folder/'asset.json').relative_to(ROOT/'assets'))
    index_path.write_text(json.dumps(index, indent=2)+'\n')


if __name__ == '__main__':
    build()
