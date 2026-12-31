import sys,cv2,torch,json,io,base64,numpy as np
from pathlib import Path
from PIL import Image,ImageOps,ImageDraw
R=Path('D:/Milad/Training/FLUX2');sys.path.insert(0,str(R/'scripts'))
from face_arcface import load_arcface,alignment_theta,face_embedding,TEMPLATE
torch.set_num_threads(4);cv2.setNumThreads(2);net=load_arcface(R/'models/arcface-r50.safetensors');det=cv2.FaceDetectorYN.create(str(R/'models/face_detection_yunet_2023mar.onnx'),'',(768,1024),.7,.3)
O=Path('D:/Milad/TryOnData/mahalli-v1/fulldata')
def load(p): return np.asarray(ImageOps.pad(ImageOps.exif_transpose(Image.open(p)).convert('RGB'),(768,1024),method=Image.Resampling.LANCZOS,color=(127,)*3))
def lm(a):
    h,w=a.shape[:2];det.setInputSize((w,h));_,f=det.detect(cv2.cvtColor(a,cv2.COLOR_RGB2BGR));return None if f is None else max(f,key=lambda x:x[-1])[4:14].reshape(5,2)
def sim(a,b): # similarity transform a->b
    x,y=np.asarray(a,float).T;A=np.zeros((10,4));A[0::2]=np.c_[x,-y,np.ones(5),np.zeros(5)];A[1::2]=np.c_[y,x,np.zeros(5),np.ones(5)];q=np.linalg.lstsq(A,np.asarray(b,float).ravel(),rcond=None)[0];return np.array([[q[0],-q[1],q[2]],[q[1],q[0],q[3]]])
def ell(l,shape,feather):
    e=(l[0]+l[1])/2;m=(l[3]+l[4])/2;d=np.linalg.norm(l[0]-l[1]);v=m-e;c=e+.5*v;M=np.zeros(shape[:2],np.float32);cv2.ellipse(M,(tuple(map(float,c)),(2.1*d,2.35*np.linalg.norm(v)),float(np.degrees(np.arctan2(v[1],v[0]))-90)),1.,-1);return cv2.GaussianBlur(M,(0,0),feather)[...,None]
@torch.no_grad()
def chip(c): return torch.nn.functional.normalize(net(torch.from_numpy(c.astype(np.float32)).permute(2,0,1)[None]/127.5-1),dim=-1)[0].numpy()
def emb(a,l,inner=False):
    c=cv2.warpAffine(a,sim(l,TEMPLATE),(112,112),flags=cv2.INTER_LINEAR)
    if inner: w=ell(TEMPLATE,c.shape,2);c=c*w+127*(1-w)
    return chip(c)
def paste(src,ls,dst,ld):
    w=cv2.warpAffine(src,sim(ls,ld),dst.shape[1::-1],flags=cv2.INTER_CUBIC);m=ell(ld,dst.shape,3);return np.clip(w*m+dst*(1-m),0,255).round().astype(np.uint8)
