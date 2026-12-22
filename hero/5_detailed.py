import pickle,time,numpy as np
from monocarta.dense import dense_cloud
cam,mp=pickle.load(open('map.pkl','rb')); t=time.time(); P,C=dense_cloud(cam,mp); print(len(P),time.time()-t); np.savez('dense.npz',P=P,C=C)
