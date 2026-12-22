import sys,pickle,time
sys.path.insert(0,'MonoCarta/apps')
import numpy as np

sn,fin,c=pickle.load(open('snap.pkl','rb'));cam,mp=pickle.load(open('map.pkl','rb'))
n=len(sn);k=np.arange(n);t=k/(n-1);a=np.deg2rad(-48+96*t);R=8.6-np.sin(t*np.pi);h=2.2+1.3*np.sin(t*2*np.pi+.6)
gt=np.stack([np.sin(a)*R,h,np.cos(a)*R],1);ok=[i for i,s in enumerate(sn) if s.T_cw is not None]
print(len(c),len(ok)); G=gt[ok] if len(c)==len(ok) else gt[-len(c):]
mc,mg=c.mean(0),G.mean(0);U,S,Vt=np.linalg.svd((G-mg).T@(c-mc)/len(c));D=np.diag([1,1,np.sign(np.linalg.det(U@Vt))])
Rm=U@D@Vt;s=np.trace(np.diag(S)@D)/((c-mc)**2).sum(1).mean();tr=mg-s*Rm@mc
e=np.linalg.norm(s*c@Rm.T+tr-G,axis=1);print('ATE rmse',np.sqrt((e**2).mean()),'letter width 10, path',np.linalg.norm(np.diff(G,axis=0),axis=1).sum())
np.savez('align.npz',R=Rm,s=s,t=tr)
