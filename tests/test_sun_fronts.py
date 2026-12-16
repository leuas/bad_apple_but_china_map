from types import SimpleNamespace

import numpy as np

from badapple_china.sun_fronts import Proposal, _examples, _means, front_fit, propose, select, windows
from badapple_china.sun_matcher import Clip


def test_integral_means_match_direct_crops():
    gray = np.arange(2*12*14, dtype=np.uint8).reshape(2,12,14)
    means = _means(gray, 8)
    for t, y, x in np.ndindex(means.shape):
        np.testing.assert_allclose(means[t,y,x], gray[t,2*y:2*y+6,2*x:2*x+8].mean())


def test_propagation_rejects_simultaneous_flash():
    sweep = np.arange(16)[None,None,:] < 3*np.arange(6)[:,None,None]
    sweep = np.broadcast_to(sweep, (6,12,16))
    flash = np.broadcast_to(np.arange(6)[:,None,None] > 2, sweep.shape)
    fit, spread = front_fit(np.stack([sweep,flash])*100)
    assert fit[0] > .9 and spread[0] > 1
    assert fit[1] == spread[1] == 0


def test_windows_join_runs_without_new_cuts_or_bridging_grid_changes():
    records = []
    for i in range(14):
        width = 40 if i != 6 else 80
        records.append(dict(frame=i, events=["a" if i<3 else "b"],
                            crops=[[0,0,width,width*3//4,2,2,32,i,0]]))
    assert list(windows(records)) == [((0,0,40,30),0,6,1)]


def test_forward_playback_can_mirror_but_not_reverse():
    gray = np.zeros((5,32,32), np.uint8)
    for t in range(5):
        gray[t,:,:4*t] = 130
    disks = SimpleNamespace(gray=gray)
    sites = np.array([[0,0,32,0,0]])
    goal = (gray[:,:12,15::-1] > 63).astype("f")
    def matches(frames):
        return list(propose(disks, sites, [((0,0,40,30),0,5,1,frames,.1)]))
    assert {p.source.turn for p in matches(goal)} == {2,4}
    assert not matches(goal[::-1])


def test_selection_never_overwrites_a_previous_choice_or_duplicates_a_front():
    disks = SimpleNamespace(keys=["a"]*10)
    left, right = (0,0,40,30), (40,0,80,30)
    a,b = Clip(100,30,16,0), Clip(500,30,16,0)
    best = Proposal(left,0,6,2,a,.05,2)
    conflict = Proposal(left,4,9,1,b,.1,1)
    copy = Proposal(right,0,6,1,a.advance(),.05,1)
    other = Proposal(right,0,6,1,b,.1,.9)
    assert select([copy,conflict,other,best],disks) == [best,other]


def test_examples_match_json_boxes_to_decoded_transitions():
    change = dict(box=[10,20,50,50],first=940,last=949,cuts=2,error=.1)
    hit = dict(box=(10,20,50,50),frame=948,decoded=[22,80])
    assert _examples([change],[hit]) == [change]
