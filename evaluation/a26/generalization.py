"""A26 five-factor protocol, adapted from the A18 v2 protocol document.

350 unique rollout seeds, but A/C/D/E explicitly reuse the paired plain layout
seed. B is a fresh heldout draw INSIDE the configured training box, per A18v2.
"""
from copy import deepcopy
import hashlib,json
from pathlib import Path
import sys
import numpy as np

REPO=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(REPO/'src'))
FIRST=2600000
KINDS=('lighting','distractors','floor_texture','colour_cast','overexposure','noise_blur','camera_pitch')
COUNTS=dict(plain=50,A=100,B=50,C=50,D=50,E=50)
PDF_SHA256='3dedd39d76e15633771d0de267d14b1a24bc073029e6f936350112f96a5fde4a'
KOSMO=json.loads((REPO/'configs/examples/a26_kosmo_layouts_v2.json').read_text())


def manifest():
    cases=[]
    for category,count in COUNTS.items():
        for i in range(count):
            seed=FIRST+len(cases)
            base=i%50
            kind=KINDS[i%7] if category=='A' else dict(plain='ordinary',B='heldout_layout',C='switch_larger' if i%2==0 else 'switch_smaller',D='arm_posture',E='a26_kosmo_home_v2' if i%2==0 else 'a26_kosmo_office003_v2').get(category)
            row=dict(id=f'{category}{i:03d}',category=category,case=i,seed=seed,layout_seed=seed if category in ('plain','B') else FIRST+base,
                base=base if category!='B' else None,kind=kind)
            if category=='A':
                row['parameters']={
                    'lighting':dict(dome_scale=.15,key_warm_rgb=[1.,.72,.45],key_down_deg=35.),
                    'distractors':dict(display_only=True,asset_ids=['object:project:a26_kosmo_prop_'+n+'_v2' for n in KOSMO['distractors']],positions_xy_m=[[-4.6,-.3],[-4.4,.1],[-4.15,.45],[-4.,.7]],source_repo=KOSMO['repo_id'],revision=KOSMO['revision']),
                    'floor_texture':dict(texture='evaluation/a10_dr/textures/checker_tiles.png',display_only=True),
                    'colour_cast':dict(rgb_gains=[.72,.92,1.28]),'overexposure':dict(ev=1.),
                    'noise_blur':dict(blur_sigma_px=2.5,noise_sigma=18/255),
                    'camera_pitch':dict(degrees_down=12.),
                }[kind]
            elif category=='C':row['parameters']=dict(scale=1.15 if i%2==0 else .85,mass_power=3,inertia_power=5)
            elif category=='D':row['parameters']=dict(min_room_clearance_m=.03,maximum_draws=64)
            elif category=='E':row['parameters']=dict(scene=kind,source_repo=KOSMO['repo_id'],revision=KOSMO['revision'],**KOSMO['scenes'][kind],carry='Preserve trained switch and original task-scenes008 local fixture; rigidly transplant robot/switch/fixture')
            else:row['parameters']=dict(xy_half_range_m=.2,yaw_half_range_deg=15.)
            cases.append(row)
    assert len(cases)==len({c['seed'] for c in cases})==350
    return dict(schema='a26_generalization_kosmo_v2',reference='A18 pouring generalization notes (PDF), 2026-11-23 v2',
        reference_sha256=PDF_SHA256,
        frame_fps=50,budget_s=60,counts=COUNTS,cases=cases,
        pairing='A/C/D/E pair the same plain layout; only rollout/policy and perturbation seeds are globally unique',
        B_definition='New heldout layouts within training ranges; outside-range B is excluded per A18v2')


def pick(seed):
    if not FIRST<=seed<FIRST+350:raise ValueError('Seed outside immutable A26 manifest')
    return deepcopy(manifest()['cases'][seed-FIRST])


def arm_offsets(seed):
    rng=np.random.default_rng([int(seed),260026])
    for _ in range(64):
        result={}
        for side in ('left','right'):
            for name,lo,hi in [('shoulder_pitch',-.70,.20),('shoulder_roll',0.,.45),('shoulder_yaw',-.35,.35),('elbow',-.60,.40),('wrist_roll',-.40,.40),('wrist_pitch',-.40,.40),('wrist_yaw',-.40,.40)]:
                value=float(rng.uniform(lo,hi))
                if name=='shoulder_roll' and side=='right':value=-value
                result[f'{side}_{name}_joint']=value
        yield result


def post_image(case,view,image,frame):
    if case['category']!='A':return image
    kind=case['kind'];p=case['parameters'];out=np.asarray(image,np.float32)/255
    if kind=='colour_cast':out*=np.asarray(p['rgb_gains'],np.float32)
    elif kind=='overexposure':out*=2**p['ev']
    elif kind=='noise_blur':
        import cv2
        out=cv2.GaussianBlur(out,(0,0),p['blur_sigma_px'])
        rng=np.random.default_rng([case['seed'],int(frame),0 if view=='ego_view' else 1])
        out+=rng.normal(0,p['noise_sigma'],out.shape).astype(np.float32)
    else:return image
    return np.clip(np.rint(out*255),0,255).astype(np.uint8)


def write_manifest(path):
    data=manifest();path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    if path.exists():assert json.loads(path.read_text())==data
    else:path.write_text(json.dumps(data,indent=1)+'\n')
    return data
