import argparse,json,sys
from pathlib import Path
from capture import capture
from rig import Rig
from retarget import reconstruct
from export import write_all
def main():
 p=argparse.ArgumentParser(description='HRLX Motion Engine v0.1');p.add_argument('--video');p.add_argument('--model');p.add_argument('--observations');p.add_argument('--rig',required=True);p.add_argument('--mapping');p.add_argument('--corrections');p.add_argument('--out',required=True);a=p.parse_args()
 out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
 if a.observations:data=json.loads(Path(a.observations).read_text())
 elif a.video and a.model:data=capture(a.video,a.model,out/'observations.json')
 else:p.error('provide --observations or --video and --model')
 m=json.loads(Path(a.mapping).read_text()) if a.mapping else None
 corr=json.loads(Path(a.corrections).read_text()) if a.corrections else []
 rig=Rig(a.rig,m);motion=reconstruct(data,rig,corr);write_all(out,rig,motion)
if __name__=='__main__':main()
