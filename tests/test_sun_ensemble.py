import numpy as np

from badapple_china.sun_camera import N, stationary
from badapple_china.sun_ensemble import (
    Choice, activity, best_sequence, consensus, neighbor_report, neighbors,
)


def test_consensus_only_links_supported_touching_parallel_motion():
    flow = np.zeros((N,64,3))
    flow[:,6:10] = [(2,0,1),(5,0,1),(6,0,1),(-4,0,1)]
    flow[:,15] = (8,0,.02)
    result = consensus(flow)
    np.testing.assert_array_equal(result[0,6:10,0],[3,4,6,-4])
    assert set(neighbors(7))=={6,15}
    assert set(neighbors(8))=={0,9,16}


def test_natural_priority_does_not_reward_panning_a_still_or_exposure_offsets():
    a = np.zeros((1,6,12,16),np.float32)
    for t in range(6):
        a[:,t,:,t:t+5] = 80
    natural,excess = activity(a,a[:,1:])
    assert natural[0]>0 and excess[0]==0
    natural,excess = activity(a,a[:,:-1])
    assert natural[0]==0 and excess[0]>0
    flash = a[:,:1]+np.arange(6)[None,:,None,None]*5
    assert activity(flash,flash[:,1:])[0][0]==0


def choice(start,n,key,v,energy=.01):
    return Choice(start,np.zeros(5),stationary(n),np.tile([v,0,1],(n-2,1)),energy,energy,(key,))


def test_select_complete_timeline_while_reserving_exposures_and_rewarding_neighbors():
    a,b = choice(0,4,1,1),choice(4,4,2,1)
    against = choice(0,8,3,-1)
    with_flow = choice(0,8,4,1,.012)
    edges = {1:[(0,a)],2:[(1,b),(0,against),(0,with_flow)]}
    adjacent = [(np.ones(8,bool),np.tile([3,0,1],(8,1)))]
    assert best_sequence(edges,2,set(),[])[0] is against
    assert best_sequence(edges,2,set(),adjacent)[0] is with_flow
    assert best_sequence(edges,2,{3,4},adjacent)==[a,b]


def test_neighbor_comparison_uses_common_support():
    target = np.zeros((3,64,3))
    target[:,1:3] = [1,0,1]
    before = target.copy()
    before[:,2,0] = -1
    ok = target[:,:,2]>0
    limited = ok.copy()
    limited[1,1] = False
    data = neighbor_report(target,{"b3":before,"c":target},{"b3":ok,"c":limited})
    assert (data["eligible"],data["common"])==(3,2)
    assert data["b3"]["matched"]["opposed"]==2
    assert data["c"]["matched"]["mean_cosine"]==1
