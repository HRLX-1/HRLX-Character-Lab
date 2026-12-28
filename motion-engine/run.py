import argparse,json,sys
from pathlib import Path
from capture import capture,capture_advanced
from rig import Rig
from retarget import reconstruct
from advanced import reconstruct_advanced
from export import write_all
def main():
 p=argparse.ArgumentParser(description='HRLX Motion Engine v0.2');p.add_argument('--video');p.add_argument('--model');p.add_argument('--observations');p.add_argument('--rig',required=True);p.add_argument('--mapping');p.add_argument('--corrections');p.add_argument('--out',required=True);p.add_argument('--profile',choices=['advanced','baseline'],default='advanced');p.add_argument('--subframes',type=int,choices=[1,2,4],default=1,help='Optional baked interpolation at 1x/2x/4x source cadence; no new capture information');p.add_argument('--skip-skin-floor',action='store_true',help='Skip sampled skin floor QA (unsupported rigs only)');a=p.parse_args()
 out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
 if a.observations:data=json.loads(Path(a.observations).read_text())
 elif a.video and a.model:data=(capture if a.profile=='baseline' else capture_advanced)(a.video,a.model,out/'observations.json')
 else:p.error('provide --observations or --video and --model')
 m=json.loads(Path(a.mapping).read_text()) if a.mapping else None
 corr=json.loads(Path(a.corrections).read_text()) if a.corrections else []
 if a.profile=='baseline' and a.subframes!=1:p.error('subframes require advanced profile')
 rig=Rig(a.rig,m);motion=reconstruct(data,rig,corr) if a.profile=='baseline' else reconstruct_advanced(data,rig,corr,not a.skip_skin_floor,a.subframes);write_all(out,rig,motion)
if __name__=='__main__':main()
