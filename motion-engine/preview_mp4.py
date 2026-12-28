"""Synchronized reference and target FK, including alternate camera angle."""
import cv2,numpy as np,json,argparse
from pathlib import Path
def render(video,motion,out):
 m=json.loads(Path(motion).read_text());cap=cv2.VideoCapture(video);fps=cap.get(cv2.CAP_PROP_FPS);h=640;pw=360;w=pw*3
 writer=cv2.VideoWriter(out,cv2.VideoWriter_fourcc(*'mp4v'),fps,(w,h))
 if not writer.isOpened():raise RuntimeError('Cannot open video output')
 pts=np.asarray([p for f in m['joints'] for p in f.values()]);y0=pts[:,1].min();dy=pts[:,1].max()-y0;cx=(pts[:,0].min()+pts[:,0].max())/2;cz=(pts[:,2].min()+pts[:,2].max())/2;scale=min(500/dy,310/max(.1,np.ptp(pts[:,0]),np.ptp(pts[:,2])))
 def draw(canvas,j,theta,x0,i):
  co,si=np.cos(theta),np.sin(theta)
  def xy(p):return int(x0+pw/2+scale*((p[0]-cx)*co+(p[2]-cz)*si)),int(h*.88-scale*(p[1]-y0))
  cv2.line(canvas,(x0+25,int(h*.88)),(x0+pw-25,int(h*.88)),(73,77,88),1,cv2.LINE_AA)
  for a,b in m['edges']:
   color=(255,198,95) if b.endswith('.L') else (104,150,255) if b.endswith('.R') else (220,222,227)
   cv2.line(canvas,xy(j[a]),xy(j[b]),color,5,cv2.LINE_AA)
  for name,p in j.items():
   if name.startswith('soft_'):continue
   color=(255,198,95) if name.endswith('.L') else (104,150,255) if name.endswith('.R') else (220,222,227)
   if name.startswith('foot.') and m['contacts'][name[-1]][i]:color=(126,240,126)
   cv2.circle(canvas,xy(p),8 if name=='head' else 4,color,-1,cv2.LINE_AA)
 i=0
 while True:
  ok,f=cap.read()
  if not ok:break
  idx=min(len(m['joints'])-1,round(i*m['fps']/fps));j=m['joints'][idx]
  im=np.full((h,w,3),(30,32,40),np.uint8);r=min((pw-14)/f.shape[1],(h-65)/f.shape[0]);f=cv2.resize(f,None,fx=r,fy=r);a=(pw-f.shape[1])//2;b=40+(h-45-f.shape[0])//2;im[b:b+f.shape[0],a:a+f.shape[1]]=f
  draw(im,j,0,pw,idx);draw(im,j,np.pi/2,2*pw,idx)
  for x,txt in [(12,'REFERENCE'),(pw+12,'TARGET FRONT'),(2*pw+12,'TARGET SIDE')]:cv2.putText(im,txt,(x,27),cv2.FONT_HERSHEY_SIMPLEX,.55,(220,222,227),1,cv2.LINE_AA)
  cv2.putText(im,f'{i/fps:.2f}s | {i+1}/{len(m["joints"])}',(pw+15,h-18),cv2.FONT_HERSHEY_SIMPLEX,.5,(200,210,230),1,cv2.LINE_AA);writer.write(im);i+=1
 writer.release();cap.release()
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('video');p.add_argument('motion');p.add_argument('out');a=p.parse_args();render(a.video,a.motion,a.out)
