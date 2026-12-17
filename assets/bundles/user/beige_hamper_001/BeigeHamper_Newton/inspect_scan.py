from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / 'source/output/ply-result/point_cloud/iteration_100/point_cloud.ply'
QA = ROOT / 'qa'
QA.mkdir(exist_ok=True)

def read_ply(path=SOURCE):
    with path.open('rb') as f:
        header = b''
        while not header.endswith(b'end_header\n'):
            line = f.readline()
            if not line: raise ValueError('invalid PLY')
            header += line
        offset = f.tell()
    lines = header.decode('ascii').splitlines()
    n = int(next(x.split()[2] for x in lines if x.startswith('element vertex ')))
    names = [x.split()[2] for x in lines if x.startswith('property float ')]
    data = np.memmap(path, mode='r', dtype='<f4', offset=offset, shape=(n, len(names)))
    return header, names, data

def projection(data, filename, axes=(0,1), box=((-4,4),(-5,5),(-1.3,.4)), ppu=180, step=.5, reverse=False):
    xyz=data[:,:3]
    mask=np.all([(xyz[:,i]>=lo)&(xyz[:,i]<=hi) for i,(lo,hi) in enumerate(box)], axis=0)
    mask &= data[:,9]>-2
    p=xyz[mask]; c=np.uint8(np.clip(.5+.28209479177387814*data[mask,6:9],0,1)*255)
    depth=({0,1,2}-set(axes)).pop()
    order=np.argsort(p[:,depth])
    if reverse: order=order[::-1]
    p=p[order]; c=c[order]
    (lo,hi),(bottom,top)=box[axes[0]],box[axes[1]]
    w=int((hi-lo)*ppu)+1; h=int((top-bottom)*ppu)+1
    pixels=np.full((h,w,3),35,dtype=np.uint8)
    px=np.clip(((p[:,axes[0]]-lo)*ppu).astype(int),0,w-1)
    py=np.clip(((top-p[:,axes[1]])*ppu).astype(int),0,h-1)
    pixels[py,px]=c
    im=Image.fromarray(pixels); draw=ImageDraw.Draw(im)
    for a in np.arange(np.ceil(lo/step)*step,hi,step):
        x=int((a-lo)*ppu);draw.line((x,0,x,h),fill=(75,75,75)); draw.text((x+2,2),f'{"xyz"[axes[0]]}={a:.2f}',fill=(255,150,100))
    for a in np.arange(np.ceil(bottom/step)*step,top,step):
        y=int((top-a)*ppu);draw.line((0,y,w,y),fill=(75,75,75)); draw.text((2,y+2),f'{"xyz"[axes[1]]}={a:.2f}',fill=(255,150,100))
    im.save(QA/filename)
    print(filename, int(mask.sum()), flush=True)

if __name__=='__main__':
    _,names,data=read_ply()
    print('fields',names)
    print('xyz quantiles',np.quantile(data[:,:3],[0,.01,.1,.5,.9,.99,1],axis=0))
    hist,edges=np.histogram(data[:,2],bins=np.arange(-2,3,.025))
    print('Z peaks',[(round(float(edges[i]),3),int(hist[i])) for i in np.argsort(hist)[-12:]])
    projection(data,'room_top.png',box=((-4,4),(-5,5),(-1.3,.5)),ppu=160)
    projection(data,'room_top_low.png',box=((-4,4),(-5,5),(-1.25,-.5)),ppu=160)
