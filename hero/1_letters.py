import numpy as np,cv2
from PIL import Image,ImageDraw,ImageFont
F=ImageFont.truetype('/usr/share/fonts/opentype/inter/Inter-Bold.otf',300)
im=Image.new('L',(1600,480),0);d=ImageDraw.Draw(im);x=100
for c in 'rahul': d.text((x,380),c,font=F,fill=255,anchor='ls'); x+=F.getlength(c)+14
a=np.asarray(im)>127; ys,xs=np.where(a); print(xs.min(),xs.max(),ys.min(),ys.max())
a=a[ys.min()-40:ys.max()+41,xs.min()-40:xs.max()+41].astype(np.uint8)
s=cv2.distanceTransform(1-a,cv2.DIST_L2,5)-cv2.distanceTransform(a,cv2.DIST_L2,5)
s.astype(np.float32).tofile('sdf.raw');open('sdf.txt','w').write(f'{a.shape[1]} {a.shape[0]}');print(a.shape)
