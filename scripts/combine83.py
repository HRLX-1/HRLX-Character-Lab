import json,struct,sys,copy,pathlib
from motion_compare import GLB
src=GLB(sys.argv[1]);target=GLB(sys.argv[2]);out=pathlib.Path(sys.argv[3])
D=copy.deepcopy(target.d);buf=bytearray(target.bin)
n0=len(D['nodes']);m0=len(D['meshes']);s0=len(D['skins']);mat0=len(D['materials'])
names=['Idle_Loop','Walk_Loop','Jog_Fwd_Loop']
# Append only original geometry/skin and the three source clips.
needed=set()
for m in src.d['meshes']:
 for p in m['primitives']:
  needed.update(p['attributes'].values())
  if 'indices' in p:needed.add(p['indices'])
  for t in p.get('targets',[]):needed.update(t.values())
for s in src.d['skins']:needed.add(s['inverseBindMatrices'])
for n in names:
 for s in src.anim[n]['samplers']:needed.update([s['input'],s['output']])
am={};vm={}
for i in sorted(needed):
 a=copy.deepcopy(src.d['accessors'][i]);v=a['bufferView']
 if v not in vm:
  view=copy.deepcopy(src.d['bufferViews'][v]);off=view.get('byteOffset',0);data=src.bin[off:off+view['byteLength']]
  buf+=b'\0'*((-len(buf))%4);view['byteOffset']=len(buf);buf+=data
  vm[v]=len(D['bufferViews']);D['bufferViews'].append(view)
 a['bufferView']=vm[v];am[i]=len(D['accessors']);D['accessors'].append(a)
D['materials']+=copy.deepcopy(src.d['materials'])
for m in copy.deepcopy(src.d['meshes']):
 for p in m['primitives']:
  p['attributes']={k:am[v] for k,v in p['attributes'].items()}
  if 'indices' in p:p['indices']=am[p['indices']]
  if 'material' in p:p['material']+=mat0
  for t in p.get('targets',[]):
   for k in t:t[k]=am[t[k]]
 D['meshes'].append(m)
for s in copy.deepcopy(src.d['skins']):
 s['joints']=[x+n0 for x in s['joints']];s['inverseBindMatrices']=am[s['inverseBindMatrices']]
 if 'skeleton' in s:s['skeleton']+=n0
 D['skins'].append(s)
for n in copy.deepcopy(src.d['nodes']):
 if 'children' in n:n['children']=[x+n0 for x in n['children']]
 if 'mesh' in n:n['mesh']+=m0
 if 'skin' in n:n['skin']+=s0
 n['name']='REF_'+n.get('name','Node');D['nodes'].append(n)
# Parent both armatures and their skinned meshes together to move as separate figures.
lhs=len(D['nodes']);D['nodes'].append({'name':'Quaternius_Reference','children':[x+n0 for x in src.d['scenes'][0]['nodes']],'translation':[-.85,0,0]})
rhs=len(D['nodes']);D['nodes'].append({'name':'HRLX_V8_3','children':D['scenes'][0]['nodes'],'translation':[.85,0,0]})
D['scenes'][0]['nodes']=[lhs,rhs]
for a in D['animations']:
 name=a['name'].replace('V8_3_','');orig=copy.deepcopy(src.anim[name]);s0=len(a['samplers'])
 for s in orig['samplers']:s['input']=am[s['input']];s['output']=am[s['output']]
 for c in orig['channels']:c['sampler']+=s0;c['target']['node']+=n0
 a['samplers']+=orig['samplers'];a['channels']+=orig['channels'];a['name']='Compare_'+name
D['buffers'][0]['byteLength']=len(buf)
raw=json.dumps(D,separators=(',',':')).encode();raw+=b' '*((-len(raw))%4);buf+=b'\0'*((-len(buf))%4)
with open(out,'wb') as f:
 f.write(struct.pack('<4sII',b'glTF',2,12+8+len(raw)+8+len(buf)));f.write(struct.pack('<II',len(raw),0x4e4f534a));f.write(raw);f.write(struct.pack('<II',len(buf),0x004e4942));f.write(buf)
assert len(D['skins'])==2 and len(D['animations'])==3
print(out,len(buf))
