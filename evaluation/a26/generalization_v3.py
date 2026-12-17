"""Immutable switch-only E: ten HF scenes, five paired layouts per scene."""
from copy import deepcopy
import json
from pathlib import Path
from .generalization import REPO,FIRST,manifest as old_manifest


def manifest():
    data=old_manifest()
    layouts=json.loads((REPO/'configs/examples/a26_kosmo_switchonly_v3.json').read_text())
    names=list(layouts['scenes'])
    assert len(names)==10
    for c in data['cases']:
        if c['category']!='E':continue
        i=c['case'];scene=names[i//5]
        c['base']=i%5;c['layout_seed']=FIRST+i%5
        c['kind']=scene
        c['parameters']=dict(scene=scene,scene_index=i//5,trial=i%5,
            source_repo=layouts['repo_id'],revision=layouts['revision'],**deepcopy(layouts['scenes'][scene]),
            carry='switch_only',training_switch=layouts['training_switch'])
    data['schema']='a26_generalization_switchonly_v3'
    data['E_definition']='10 unchanged HF scenes share the same five relative plain layouts (0-4); only the trained switch is transferred'
    data['E_checker']='Source-supported mounting-wall samples with measured local depth v1; doorways and unsupported gaps are excluded'
    return data


def pick(seed):
    if not FIRST<=seed<FIRST+350:raise ValueError('Seed outside immutable A26 manifest')
    return deepcopy(manifest()['cases'][seed-FIRST])


def write_manifest(path):
    data=manifest();path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    if path.exists():assert json.loads(path.read_text())==data
    else:path.write_text(json.dumps(data,indent=1)+'\n')
    return data
