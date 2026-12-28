"""Automatic 33-point tracking; model downloaded explicitly by operator/CI."""
import cv2,numpy as np,json
from pathlib import Path
def capture(video,model,output):
 import mediapipe as mp
 from mediapipe.tasks.python import vision,BaseOptions
 cap=cv2.VideoCapture(str(video));fps=cap.get(cv2.CAP_PROP_FPS);w=int(cap.get(3));h=int(cap.get(4))
 if not fps or not w or not h:raise ValueError('Invalid/unreadable video')
 opts=vision.PoseLandmarkerOptions(base_options=BaseOptions(model_asset_path=str(model)),running_mode=vision.RunningMode.VIDEO,num_poses=1,min_pose_detection_confidence=.45,min_pose_presence_confidence=.45,min_tracking_confidence=.45)
 obs=[]
 with vision.PoseLandmarker.create_from_options(opts) as det:
  i=0
  while True:
   ok,f=cap.read()
   if not ok:break
   # preserve aspect ratio; full image allows movement through view, no predetermined crop.
   rgb=cv2.cvtColor(f,cv2.COLOR_BGR2RGB);r=det.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB,data=rgb),round(i*1000/fps))
   if r.pose_landmarks:
    pix=[[j.x,j.y,j.z,j.visibility] for j in r.pose_landmarks[0]]
    world=[[j.x,j.y,j.z,j.visibility] for j in r.pose_world_landmarks[0]]
    obs.append({'pixel':pix,'world':world})
   else:obs.append(None)
   i+=1
 cap.release()
 if len(obs)<5 or sum(x is not None for x in obs)<len(obs)*.65:raise ValueError('Too few tracked full-body poses')
 data={'schema':'HRLX.observation.v1','fps':fps,'width':w,'height':h,'frames':obs,'coordinates':'MediaPipe normalized image + camera world hip-centred metres'}
 Path(output).write_text(json.dumps(data,separators=(',',':')));return data

def capture_advanced(video, model, output):
 """Four deterministic passes; temporary lossless frame cache, never published."""
 import tempfile
 import mediapipe as mp
 from mediapipe.tasks.python import vision,BaseOptions
 from fusion import mirror_pose,camera_correct,camera_transforms,fuse,repair_identity
 cap=cv2.VideoCapture(str(video));fps=cap.get(cv2.CAP_PROP_FPS);w=int(cap.get(3));h=int(cap.get(4))
 if not fps or not w or not h:raise ValueError('Invalid/unreadable video')
 opts=vision.PoseLandmarkerOptions(base_options=BaseOptions(model_asset_path=str(model)),running_mode=vision.RunningMode.VIDEO,num_poses=1,min_pose_detection_confidence=.45,min_pose_presence_confidence=.45,min_tracking_confidence=.45)
 tracks=[]
 with tempfile.TemporaryDirectory(prefix='hrlx-frames-') as tmp:
  def detect(det,im,i,mirror):
   if mirror:im=cv2.flip(im,1)
   rgb=cv2.cvtColor(im,cv2.COLOR_BGR2RGB)
   r=det.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB,data=rgb),round(i*1000/fps))
   if not r.pose_landmarks:return None
   p={'pixel':[[j.x,j.y,j.z,j.visibility] for j in r.pose_landmarks[0]],'world':[[j.x,j.y,j.z,j.visibility] for j in r.pose_world_landmarks[0]]}
   return mirror_pose(p) if mirror else p
  first=[]
  with vision.PoseLandmarker.create_from_options(opts) as det:
   while True:
    ok,im=cap.read()
    if not ok:break
    i=len(first);first.append(detect(det,im,i,False))
    if not cv2.imwrite(str(Path(tmp)/f'{i:09d}.png'),im,[cv2.IMWRITE_PNG_COMPRESSION,1]):raise IOError('Cannot cache input frame')
  cap.release();n=len(first);tracks.append(first)
  if n<5:raise ValueError('Too few input frames')
  for reverse,mirror in [(True,False),(False,True),(True,True)]:
   row=[None]*n
   with vision.PoseLandmarker.create_from_options(opts) as det:
    for i,f in enumerate(range(n-1,-1,-1) if reverse else range(n)):
     im=cv2.imread(str(Path(tmp)/f'{f:09d}.png'))
     if im is None:raise IOError('Missing cached frame')
     row[f]=detect(det,im,i,mirror)
   tracks.append(row)
 # Camera estimates from the forward pass only; missing detections do not mask the scene.
 transforms,camqa=camera_transforms(video,tracks[0])
 corrected=[[camera_correct(p,A,w,h) for p,A in zip(row,transforms)] for row in tracks]
 fused,qa=fuse(corrected,fps,w,h)
 fused,swapped=repair_identity(fused,w,h);qa['identity_repair_frames']=sum(swapped)
 if sum(p is not None for p in fused)<n*.65:raise ValueError('Too few tracked full-body poses')
 # Invert the camera mapping for raw-pixel visualization; retarget consumes stabilized coordinates.
 for p,A in zip(fused,transforms):
  if p:
   p['stabilized_pixel']=p['pixel'];p['pixel']=camera_correct(p,np.linalg.inv(A),w,h)['pixel']
 qa['camera_valid_fraction']=sum(q['valid'] for q in camqa)/n
 qa['camera_transforms']=[a.tolist() for a in transforms]
 qa['camera_matches']=camqa
 data={'schema':'HRLX.observation.v2','fps':fps,'width':w,'height':h,'frames':fused,'coordinates':'MediaPipe image + stabilized pixels + camera-roll-corrected hip-centred metres','capture_quality':qa}
 Path(output).write_text(json.dumps(data,separators=(',',':')));return data
