"""Fitted modular wardrobe prototypes, using normalized body landmarks."""
import numpy as np

def specifications(xyz, height, sex):
    x,y,z=(xyz/height).T
    ax=np.abs(x)
    scalp=(z>.91)&((z>.95)|(y>-.018))
    # All meshes are separate slots, never replacements for body geometry.
    specs=[
      ("hair_short","hair",scalp,.004,(.065,.027,.011),.82,0.0,"head"),
      ("hair_cropped","hair",scalp&(z>.935),.002,(.035,.017,.009),.85,0.0,"head"),
      ("hair_swept","hair",scalp,.009,(.12,.055,.022),.76,0.0,"head"),
      ("linen_tunic","top",(z>.49)&(z<.805)&(ax<.17),.009,(.42,.30,.16),.93,0.0,None),
      ("wool_trousers","legs",(z>.095)&(z<.56)&(ax<.145),.008,(.095,.13,.16),.91,0.0,None),
      ("leather_boots","feet",(z<.145)&(ax<.15),.009,(.085,.037,.016),.83,0.0,None),
      ("leather_belt","waist",(z>.535)&(z<.57)&(ax<.12),.014,(.13,.058,.022),.79,0.0,None),
      ("guard_vest","armor",(z>.58)&(z<.79)&(ax<.108),.019,(.21,.24,.27),.43,.65,None),
    ]
    if sex=="male":
        beard=(z>.846)&(z<.902)&(y<-.012)&(ax<.057)
        specs += [
          ("beard_short","beard",beard,.0035,(.058,.023,.011),.88,0.0,"head"),
          ("beard_full","beard",beard,.008,(.075,.029,.012),.86,0.0,"head"),
        ]
    return specs
