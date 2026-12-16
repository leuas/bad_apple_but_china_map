from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from badapple_china.sun_camera import Take, affine, constrain, corners, fit, stationary, timeline, valid
from badapple_china.sun_camera_render import check_path, components, manifest, tile
from badapple_china.sun_event_metrics import _transition


@pytest.mark.parametrize("turn", [0,2,4,6])
def test_inverse_map_and_actual_screen_pan(turn):
    source = np.zeros((360,400,3),np.uint8)
    source[100:220,100:260,0] = np.arange(160)
    site = np.array([50,50,80,0,turn])
    crop = [0,0,160,120,100,100,160,0,turn]
    pose = dict(dx=0,dy=0,angle=0,zoom=1,affine=affine(site,stationary(1)[0]))
    image = Image.fromarray(source)
    base = np.asarray(tile(image,crop,pose))
    direct = image.transform((160,120),Image.Transform.AFFINE,pose["affine"],Image.Resampling.BICUBIC)
    np.testing.assert_array_equal(base,np.asarray(direct))
    pose.update(dx=3,affine=affine(site,[3,0,0,1]))
    moved = np.asarray(tile(image,crop,pose))
    np.testing.assert_array_equal(moved[:,2:-5],base[:,5:-2])
    points = corners(affine(site,[2,3,6,1.04]))
    u,v = points[1]-points[0],points[3]-points[0]
    assert abs(u@v)<1e-7
    assert np.linalg.norm(u)/np.linalg.norm(v)==pytest.approx(4/3)


def test_path_budget_and_invalid_archive_boundaries():
    p = stationary(12)
    p[:,0] = np.arange(12)**2
    p[:,2] = np.arange(12)*4
    p[:,3] += np.arange(12)*.03
    bounded = constrain(p[None],np.array([64]),4)[0]
    check_path("b3",bounded,64)
    assert np.linalg.norm(np.diff(bounded[:,:2],axis=0),axis=1).max()<=4.00001
    with pytest.raises(ValueError):
        check_path("b1",bounded,64)
    with pytest.raises(ValueError):
        check_path("b3",p,64)
    mask = np.zeros((1025,1025),int)
    disks = SimpleNamespace(keys=["event"]*12,slices={"event":slice(0,12)},invalid={"event":mask})
    site = np.array([100,200,80,0,0])
    assert valid(disks,site,bounded)
    assert not valid(disks,site+[0,0,0,1,0],bounded)
    mask[225:,144:] = 1
    assert not valid(disks,site,bounded)
    assert not valid(disks,np.array([12,12,80,0,0]),bounded)


def test_moving_natural_boundary_not_an_independent_crop_per_frame():
    # A fixed vertical edge in the source, a right-moving edge in the goal.
    gray = np.zeros((9,512,512),np.uint8)
    gray[:,:,70:] = 126
    goal = np.broadcast_to(np.arange(32)[None,None,:]>=np.arange(12,21)[:,None,None],(9,24,32)).astype("f")
    path = fit(gray,np.array([[100,100,80,0,0]]),stationary(9)[None],goal,np.zeros((9,3)),"b1")[0]
    check_path("b1",path,80)
    assert path[0,0]-path[-1,0] > 12
    np.testing.assert_allclose(np.diff(path[:,0],n=2),0,atol=1e-6)


def test_edits_and_attribution_respect_shot_identity():
    short = Take(np.zeros(5),stationary(5),.01)
    long = Take(np.zeros(5),stationary(10),.015)
    options = {(0,1):short,(1,2):short,(0,2):long}
    assert timeline(options,2)==[long]
    long.loss = .2
    assert timeline(options,2)==[short,short]
    old = ("event",2048,50,90,150,(2,42),16)
    assert _transition(old,("event",2048,51,91,149,(2,42),17))==0
    assert _transition(old,(*old[:5],(2,43),17))==1
    assert _transition(old,(*old[:6],18))==1
    base = np.zeros(2,dtype=np.int16)
    bright = np.array([4,6],dtype=np.int16)
    assert components(base,bright,bright)==[10,0,10,10]
    assert components(base,base,bright)==[0,10,10,0]
    assert components(base,bright,base)==[10,10,0,0]


def test_manifest_checks_exposure_ids_across_overlapping_event_clocks():
    rows = [{"id":str(i),"utc":str(i),"epoch":i} for i in range(150)]
    mask = np.zeros((1025,1025),int)
    disks = SimpleNamespace(keys=["slow"]*150+["fast"]*150,
                            slices={"slow":slice(0,150),"fast":slice(150,300)},
                            groups={"slow":rows,"fast":rows},invalid={"slow":mask,"fast":mask})
    shots = [dict(cell=i,start=0,stop=150,x=20+100*(i%8),y=20+100*(i//8),width=80,
                  event="slow" if i else "fast",index=0,turn=0,path=stationary(150).tolist())
             for i in range(64)]
    frames = manifest(disks,"b1",shots)
    assert len(frames)==150 and all(len(f["crops"])==64 for f in frames)
    shots[1]["x"] = shots[0]["x"]
    with pytest.raises(ValueError,match="Repeated frame"):
        manifest(disks,"b1",shots)
