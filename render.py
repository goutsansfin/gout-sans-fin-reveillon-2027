import argparse
from pathlib import Path
import cv2
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent

def render(source, output, strength=0.65):
    if not 0 <= strength <= 1:
        raise ValueError('Intensité entre 0 et 1')
    im = Image.open(source).convert('RGB')
    rgb = np.asarray(im)
    h,w = rgb.shape[:2]
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    l = lab[:,:,0]
    clahe = cv2.createCLAHE(clipLimit=1.35, tileGridSize=(8,8)).apply(l.astype(np.uint8)).astype(np.float32)
    detail = l-cv2.GaussianBlur(l,(0,0),0.9)
    rng = np.random.default_rng(2027)
    grain = rng.normal(0,0.65,l.shape).astype(np.float32)
    highlights = np.maximum(l-190,0)/65
    lab[:,:,0] = np.clip(l+strength*(0.17*(clahe-l)+0.24*detail-5*highlights**2+grain),0,255)
    lab[:,:,1:] = 128+(lab[:,:,1:]-128)*(1-0.055*strength)
    edited = cv2.cvtColor(np.rint(lab).astype(np.uint8),cv2.COLOR_LAB2RGB)
    # Masque doux limité à la photographie, protection exacte des textes et du panda.
    mask = np.zeros((h,w),np.float32)
    mask[int(.34*h):int(.765*h),:] = 1
    mask[int(.42*h):int(.70*h),:int(.255*w)] = 0
    mask = cv2.GaussianBlur(mask,(0,0),max(1,w*.009))
    mask[:int(.33*h)] = 0
    mask[int(.77*h):] = 0
    mask[int(.43*h):int(.69*h),:int(.24*w)] = 0
    out = np.rint(rgb*(1-mask[:,:,None])+edited*mask[:,:,None]).astype(np.uint8)
    assert np.array_equal(out[mask==0],rgb[mask==0])
    output = Path(output); output.parent.mkdir(parents=True,exist_ok=True)
    Image.fromarray(out).save(output,format='PNG',compress_level=6,**({'icc_profile':im.info['icc_profile']} if 'icc_profile' in im.info else {}))
    print(f'{output}: {w} x {h}, PNG sans perte')

if __name__ == '__main__':
    p=argparse.ArgumentParser(); p.add_argument('--source',default=ROOT/'assets/affiche.png'); p.add_argument('--output',default=ROOT/'output/affiche.png'); p.add_argument('--strength',type=float,default=.65); a=p.parse_args(); render(a.source,a.output,a.strength)
