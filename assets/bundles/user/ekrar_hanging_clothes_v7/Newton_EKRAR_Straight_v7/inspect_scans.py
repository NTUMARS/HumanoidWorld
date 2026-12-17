from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw

ROOT=Path(__file__).resolve().parent
QA=ROOT/'qa'; QA.mkdir(exist_ok=True)

def read_ply(path):
    with open(path,'rb') as f:
        lines=[]
        while True:
            line=f.readline(); lines.append(line)
            if line.strip()==b'end_header': break
            if not line: raise ValueError('Missing PLY header')
        offset=f.tell()
    header=b''.join(lines)
    text=header.decode('ascii').splitlines()
    assert 'format binary_little_endian 1.0' in text
    n=int(next(x.split()[2] for x in text if x.startswith('element vertex ')))
    props=[x.split() for x in text if x.startswith('property ')]
    assert all(x[1]=='float' for x in props)
    names=[x[2] for x in props]
    data=np.memmap(path,dtype='<f4',offset=offset,shape=(n,len(names)),mode='r')
    return header,names,data

def source(name):
    return ROOT/'source'/name/'output/ply-result/point_cloud/iteration_100/point_cloud.ply'

def project(d, path, axes=(0,1), box=None, ppu=150, reverse=False, grid=.5):
    if box is None: box=[(-4,4),(-4,4),(-1.5,1)]
    mask=np.all([(d[:,i]>=lo)&(d[:,i]<=hi) for i,(lo,hi) in enumerate(box)],axis=0)
    mask &= d[:,9]>-1
    p=d[mask,:3];c=np.uint8(np.clip(.5+.28209479177387814*d[mask,6:9],0,1)*255)
    depth=({0,1,2}-set(axes)).pop();order=np.argsort(p[:,depth])
    if reverse:order=order[::-1]
    p=p[order];c=c[order]
    (lo,hi),(bottom,top)=box[axes[0]],box[axes[1]]
    w=int((hi-lo)*ppu)+1;h=int((top-bottom)*ppu)+1
    pixels=np.full((h,w,3),215,np.uint8)
    px=np.clip(((p[:,axes[0]]-lo)*ppu).astype(int),0,w-1)
    py=np.clip(((top-p[:,axes[1]])*ppu).astype(int),0,h-1)
    pixels[py,px]=c
    im=Image.fromarray(pixels);draw=ImageDraw.Draw(im)
    if grid:
        for a in np.arange(np.ceil(lo/grid)*grid,hi,grid):
            x=int((a-lo)*ppu);draw.line((x,0,x,h),fill=(120,140,150));draw.text((x+2,2),f'{"xyz"[axes[0]]}={a:.2f}',fill=(255,70,10))
        for a in np.arange(np.ceil(bottom/grid)*grid,top,grid):
            y=int((top-a)*ppu);draw.line((0,y,w,y),fill=(120,140,150));draw.text((2,y+2),f'{"xyz"[axes[1]]}={a:.2f}',fill=(255,70,10))
    im.save(QA/path)

if __name__=='__main__':
    for name in ['clothes1','clothes2']:
        _,fields,d=read_ply(source(name))
        print(name,len(d),fields,flush=True)
        print(np.quantile(d[:,:3],[0,.01,.1,.5,.9,.99,1],axis=0),flush=True)
        project(d,name+'_top.png',box=[(-4,4),(-4,4),(-1.6,.5)])
        project(d,name+'_low.png',box=[(-4,4),(-4,4),(-1.6,-.3)])
