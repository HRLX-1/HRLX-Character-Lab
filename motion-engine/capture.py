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
