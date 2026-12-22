"""Draws the README banner from a finished MonoCarta run (see run.py): the real map points,
camera poses, keyframes and tracked features of every frame. Only the look is chosen here."""
import sys,pickle,os
import numpy as np,cv2
from PIL import Image
sys.path.insert(0,'MonoCarta/apps')
W,H,Z=1200,440,2
sn,fin,cen=pickle.load(open('snap.pkl','rb')); cam,_=pickle.load(open('map.pkl','rb'))
al=np.load('align.npz'); R,s,t=al['R'],float(al['s']),al['t']
up=lambda p:s*np.asarray(p).reshape(-1,3)@R.T+t   # map units -> scene units, y up
if os.path.exists('dense.npz'): d=np.load('dense.npz'); DP,DC=up(d['P']),d['C']
else: DP,DC=up(fin.display_points),fin.display_colors
k=(DP[:,1]<.12)|(DC.max(1)>132); DP,DC=DP[k],DC[k]  # hide background-colored fringe around the letters
def ss(a): a=np.clip(a,0,1); return a*a*(3-2*a)
class View:
    def __init__(s_,yaw,pitch=25,rad=26.,focus=(.5,.75,1.9)):
        y,p=np.deg2rad(yaw),np.deg2rad(pitch); o=np.array([np.sin(y)*np.cos(p),np.sin(p),np.cos(y)*np.cos(p)])
        z=-o; x=np.cross(z,[0,1,0]); x/=np.linalg.norm(x); s_.R=np.stack([x,np.cross(z,x),z]); s_.c=np.array(focus)+rad*o; s_.f=1.33*W*Z
    def __call__(s_,p):
        q=(np.asarray(p).reshape(-1,3)-s_.c)@s_.R.T; return np.stack([q[:,0]/q[:,2]*s_.f+W*Z/2,q[:,1]/q[:,2]*s_.f+H*Z*.5],1),q[:,2]
def theme(dark):
    page=np.array((13,17,23) if dark else (255,255,255),np.float32)
    def col(c):
        c=np.asarray(c,np.float32)
        if dark: return np.minimum(c*1.12,255)
        return np.clip(c+(255-c.max(-1,keepdims=True)-c.min(-1,keepdims=True)),0,255)*.92
    return page,col
def near(p):  # floor points dissolve away from the word
    r=np.hypot(p[:,0]/1.5,p[:,2]); return np.where(p[:,1]>.12,1,.42*ss((6.6-r)/4))*(np.abs(p[:,0])<14)*(p[:,1]<4)
def points(cv,v,p,c,size,alpha,page):
    a=alpha*near(p); k=a>.03; p,c,a=p[k],c[k],a[k,None]; px,z=v(p); o=np.argsort(-z)
    px=px[o].astype(int); c=(page+(c[o]-page)*a[o]).astype(np.uint8); hs=np.clip(np.rint(size*21/z[o]),1,6).astype(int)
    for dy in range(hs.max()):
        for dx in range(hs.max()):
            m=(hs>max(dx,dy)); x,y=px[m,0]+dx,px[m,1]+dy; q=(x>=0)&(x<W*Z)&(y>=0)&(y<H*Z); cv[y[q],x[q]]=c[m][q]
def lines(cv,v,a,b,c,th,op=1.):
    L=cv.copy() if op<1 else cv; pa,_=v(a); pb,_=v(b); c=np.broadcast_to(np.asarray(c,float),(len(pa),3))
    for p,q,k in zip(pa*16,pb*16,c): cv2.line(L,(int(p[0]),int(p[1])),(int(q[0]),int(q[1])),tuple(map(float,k)),th,cv2.LINE_AA,4)
    if op<1: cv2.addWeighted(L,op,cv,1-op,0,dst=cv)
C4=cam.rays(np.array([[0,0],[960,0],[960,540],[0,540]],float)); C4=np.column_stack([C4,np.ones(4)])
def frustum(cv,v,T,depth,c,th,op=1.):
    Ti=np.linalg.inv(T); q=up((C4*depth/s)@Ti[:3,:3].T+Ti[:3,3]); o=np.repeat(up(Ti[:3,3]),4,0)
    lines(cv,v,np.r_[o,q],np.r_[q,np.roll(q,-1,0)],c,th,op)
BLUE,ORG=(79,143,196),(232,148,74)
def frame(i,yaw,mapa,dn,camop,dark,fade=1.,end=0.):
    """i: video frame shown; mapa: opacity of the live map; dn: 0..1 progress of the detailed cloud."""
    page,col=theme(dark); cv=np.empty((H*Z,W*Z,3),np.uint8); cv[:]=page.astype(np.uint8); v=View(yaw,25-15*end,26-8.2*end,(.5-.5*end,.75+.75*end,1.9-1.9*end)); S=sn[i] if i<len(sn) else fin
    g=(26,33,43) if dark else (232,235,239)
    tk=np.arange(-12,12.1,2.); e=np.full_like(tk,9.); f=np.full_like(tk,-6.); z=0*tk
    lines(cv,v,np.stack([tk*1.2,z,f],1),np.stack([tk*1.2,z,e],1),g,2); zz=np.arange(-6,9.1,2.5); e=np.full_like(zz,14.4)
    lines(cv,v,np.stack([-e,0*zz,zz],1),np.stack([e,0*zz,zz],1),g,2)
    if mapa>0:
        if len(S.display_points): points(cv,v,up(S.display_points),col(S.display_colors),2.2,.75*mapa,page)
        if len(S.points): points(cv,v,up(S.points),np.where(S.is_new[:,None],np.float32(255 if dark else 0),col(S.colors)),3.4,mapa,page)
    if dn>0:
        w=ss((dn*1.35-(DP[:,0]+7)/14*1.0)/.35) if dn<1 else np.ones(len(DP))
        points(cv,v,DP,col(DC),3.7,w,page)
    if end<1:
        base=cv.copy()
        for T in S.keyframe_poses: frustum(cv,v,T,.45,BLUE,2,.8)
    P=up(S.path)
    if len(P)>1 and end<1:
        u=np.linspace(0,1,len(P)-1)[:,None]; lines(cv,v,P[:-1],P[1:],(1-u)*np.array(BLUE)+u*np.array(ORG),5)
    if 0<end<1: a=float(ss(1-end*1.6)); cv=cv2.addWeighted(cv,a,base,1-a,0)
    if camop>0 and S.T_cw is not None:
        tp=up(S.tracked_points)[::5]; o=np.repeat(up(np.linalg.inv(S.T_cw)[:3,3]),len(tp),0)
        lines(cv,v,o,tp,ORG,2,.16*camop); frustum(cv,v,S.T_cw,1.0,ORG,5,camop)
    cv=cv2.resize(cv,(W,H),interpolation=cv2.INTER_AREA).astype(np.float32)
    if camop>0:  # what the camera sees, with the features MonoCarta uses
        im=cv2.cvtColor(S.image,cv2.COLOR_BGR2RGB); im=cv2.resize(im,(448,252),interpolation=cv2.INTER_AREA)
        for m,c in ((False,(255,154,60)),(True,(106,224,122))):
            for x,y in S.keypoints[S.is_mapped==m][::2]*448/960: cv2.circle(im,(int(x),int(y)),2,c,-1,cv2.LINE_AA)
        im=cv2.resize(im,(224,126),interpolation=cv2.INTER_AREA); cv[16:142,16:240]+= (im-cv[16:142,16:240])*camop
    x=np.arange(W)+.5; y=np.arange(H)+.5
    M=(ss(x/80)*ss((W-x)/80))[None]*(ss((H-y)/50)*ss(y/12))[:,None]; M[16:142,16:240]=np.maximum(M[16:142,16:240],camop)
    return np.clip(page+(cv-page)*M[...,None]*fade+.5,0,255).astype(np.uint8)
if __name__=='__main__':
    n=len(sn)
    F=[(n,0,0,1,0,1,1)]+[(n,0,0,1,0,1-j/6,1) for j in range(1,6)]
    A=list(range(10,n,3)); F+=[(i,-24+34*ss(j/len(A)),1,0,1,min(1,j/5),0) for j,i in enumerate(A)]
    F+=[(n if j>8 else n-1,10-3*ss(j/30),1-j/18 if j<18 else 0,j/18,max(0,1-j/8),1,0) for j in range(1,19)]
    F+=[(n,7*(1-ss(j/34)),0,1,0,1,float(ss(j/34))) for j in range(1,34)]
    def go(dark):
        L=[]
        for a in F: L.append(Image.fromarray(frame(a[0],a[1],a[2],a[3],a[4],dark,a[5],a[6])))
        return L
    if sys.argv[1]=='test':
        P=[frame(*a[:5],True,*a[5:]) for a in (F[0],F[45],F[-44],F[-20])]+[frame(*F[0][:5],False,1,1),frame(*F[60][:5],False,1,0)]
        Image.fromarray(np.vstack([np.hstack(P[i:i+2]) for i in (0,2,4)])).save('b.png')
    else:
        m=sys.argv[1]; L=[x.resize((1080,396),Image.LANCZOS) for x in go(m=='dark')]
        for q in (62,50,40):
            o=f'../assets/hero-{m}.webp'
            L[0].save(o,save_all=True,append_images=L[1:],duration=[3000]+[66]*(len(L)-1),loop=0,quality=q,method=4,kmin=0,kmax=1); print(m,len(L),q,os.path.getsize(o))
            if os.path.getsize(o)<5e6: break
