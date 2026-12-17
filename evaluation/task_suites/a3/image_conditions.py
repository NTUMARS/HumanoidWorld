import numpy as np
from PIL import Image,ImageFilter
def apply(rgb,case,frame):
 kind=case['variant']['kind']
 out={}
 for i,(view,image) in enumerate(rgb.items()):
  if kind=='noise_3':
   rng=np.random.default_rng(np.random.SeedSequence([case['scene_seed'],int(frame),i]))
   image=np.clip(np.rint(image.astype(np.float32)+rng.normal(0,3,image.shape)),0,255).astype(np.uint8)
  elif kind=='blur_3': image=np.asarray(Image.fromarray(image).filter(ImageFilter.BoxBlur(1)))
  out[view]=image
 return out
