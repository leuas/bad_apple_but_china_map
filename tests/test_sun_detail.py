import numpy as np
import pytest

from badapple_china.cli import make_parser
from badapple_china.sun_camera import _grid, fit, stationary, views
from badapple_china.sun_camera_render import check_path
from badapple_china.sun_detail import appearance, shape_error, thin, windows
from badapple_china.sun_ridges import _vectors, cut_points, feature_loss


def test_thin_marks_strokes_and_negative_space_without_wrapping():
    stroke = np.zeros((12,20),bool)
    stroke[:,8:11] = True
    np.testing.assert_array_equal(thin(stroke,3),stroke)
    np.testing.assert_array_equal(thin(~stroke,3),stroke)
    stroke[:,0] = True
    assert not thin(stroke,3)[:,0].any()
    assert not thin(np.zeros_like(stroke),3).any()


def test_contour_cost_prefers_narrow_stroke_to_equal_area_noise():
    goal = np.zeros((5,48,64),"f")
    goal[:,:,24:27] = 1
    actual = goal*130
    miss = actual.copy()
    miss[:,:,25] = 0
    noise = actual.copy()
    noise[:,:,44] = 130
    costs = shape_error(np.stack([actual,noise,miss]),goal)
    assert costs[0]<costs[1]<costs[2]


def test_appearance_ranks_without_adjusting_rgb_or_flattening_loops():
    field = np.ones((4,48,64),"f")
    loops = field*93
    loops[:,:,::2] = 151
    trials = np.stack([loops,field*122,loops+55])
    original = trials.copy()
    scores = appearance(trials,field,np.full(4,122))
    assert scores[0]<scores[1]<scores[2]
    np.testing.assert_array_equal(original,trials)


def test_pyramid_uses_same_detector_coordinates_for_both_levels():
    site = np.array([[100,220,96,0,6]])
    path = stationary(5)[None]
    path[0,:,0] = np.linspace(0,8,5)
    path[0,:,2] = np.linspace(-2,2,5)
    def ramp(size):
        values = (np.arange(size,dtype="f")+.5)*(1024/size)
        return np.broadcast_to(values,(5,size,size))
    low,high = [views(ramp(size),site,path,_grid(64)) for size in (512,1024)]
    np.testing.assert_allclose(low,high,atol=5e-5)


def test_detail_fit_keeps_camera_constraints_through_reversals():
    n = 60
    gray = np.zeros((n,512,512),np.uint8)
    gray[:,:,70:] = 125
    x = 32+4*np.sin(np.linspace(0,3*np.pi,n))
    goal = np.broadcast_to(np.arange(64)[None,None,:]>=x[:,None,None],(n,48,64)).astype("f")
    path = fit(gray,np.array([[100,100,80,0,0]]),stationary(n)[None],goal,np.zeros((n,3)),"d")[0]
    check_path("d",path,80)
    assert path[10,0]<path[30,0]-5 and path[50,0]<path[30,0]-5


def test_long_merges_only_use_complete_takes():
    stops = [0,12,25,43,60,68,150]
    shots = [dict(start=a,stop=b,path=stationary(b-a)) for a,b in zip(stops,stops[1:])]
    intervals = set(windows(shots))
    assert (0,4) in intervals and (0,5) not in intervals
    assert (5,6) in intervals
    assert all(stops[j]-stops[i]<=60 for i,j in intervals if j>i+1)


def test_select_detail_without_changing_old_commands():
    parser = make_parser()
    args = ["sun-camera","review","--source-video","local.mp4"]
    assert not parser.parse_args(args).detail
    assert parser.parse_args(args+["--detail"]).detail
    with pytest.raises(SystemExit):
        parser.parse_args(args+["--ensemble","--detail"])
    with pytest.raises(SystemExit):
        parser.parse_args(args+["--detail","--ridges"])


def test_signed_ridge_response_and_loss_distinguish_strokes_from_gaps():
    line = np.zeros((4,6,8),"f")
    line[:,:,3] = 1
    response = _vectors(line).reshape(4,2,6,8)[:,1]
    assert (response[:,:,3]>0).all()
    assert (response[:,:,2]<0).all()
    gap = 1-line
    np.testing.assert_allclose(_vectors(gap).reshape(4,2,6,8)[:,1],-response)
    goal = np.repeat(np.repeat(gap,4,1),4,2)
    candidates = 10+115*np.stack([goal,np.ones_like(goal)])
    error = feature_loss(candidates,goal)
    assert error[0]<error[1]


def test_optional_timing_breaks_respect_minimum_shot_and_quiet_holds():
    g = np.zeros((29,24,32),"f")
    assert cut_points(g)==[0,29]
    g[4:9] = 1
    g[13:15] = 1
    edges = cut_points(g)
    assert edges[:3]==[0,4,9]
    assert min(np.diff(edges))>=4
