import sys,pickle,os,time
os.environ.setdefault("OPENBLAS_NUM_THREADS","2")
sys.path.insert(0,'MonoCarta/apps')
import numpy as np
from record_demo import *
slam=build_slam(load_config('rahul.yaml'),keep_images=True); cloud=DisplayCloud(slam.camera); sn=[];path=[]
for fr in make_source(load_config('rahul.yaml')['source']):
    r=slam.process(fr)
    if r.is_keyframe: cloud.add_keyframe(slam.map,slam.reference)
    if r.frame.T_cw is not None: path.append(invert_pose(r.frame.T_cw)[:3,3])
    sn.append(take_snapshot(slam,cloud,r,fr.image,np.array(path)))
print({s:sum(x.status==s for x in sn) for s in {x.status for x in sn}},len(slam.map.keyframes),slam.map.alive.sum(),'ms',np.mean([s.milliseconds for s in sn]))
fin=final_snapshot(slam,cloud,sn[-1]); print('display',len(fin.display_points))
c=slam.trajectory().centers_w
pickle.dump((sn,fin,c),open('snap.pkl','wb')); pickle.dump((slam.camera,slam.map),open('map.pkl','wb'))
R=make_renderer(slam,fin,c,False); import cv2; cv2.imwrite('fin.png',R.draw(fin,0,''))
print(fit_floor(fin.points,c))
