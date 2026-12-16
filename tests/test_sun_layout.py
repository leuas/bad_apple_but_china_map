from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from badapple_china.cli import make_parser
from badapple_china.mars_quadtree import SIZE
from badapple_china.sun_camera import CELLS, affine, corners, stationary
from badapple_china.sun_camera_render import check_path, manifest, rasterize, tile
from badapple_china.sun_layout import partition, spatial_penalty


def test_partition_considers_late_motion_and_tiles_panel_once():
    target = np.zeros((150,480,640),bool)
    target[-1,:60,:80] = True
    target[:,130:190,327:330] = True
    leaves,_ = partition(target,np.zeros_like(target))
    cover = np.zeros(SIZE[::-1],int)
    for leaf in leaves:
        l,t,r,b = leaf.box
        cover[t:b,l:r] += 1
        assert (r-l)*3==(b-t)*4
        if l==0 and t==0:
            assert leaf.span!=16
    assert np.all(cover==1)
    assert len(leaves)<=100
    assert {leaf.span for leaf in leaves} >= {4,16}


def test_overlapping_or_incomplete_partition_is_rejected():
    for bad in (CELLS[:-1],CELLS+[CELLS[0]]):
        with pytest.raises(ValueError,match="gaps or overlaps"):
            manifest(None,"e",[],bad)


@pytest.mark.parametrize("width",[80,160,320])
def test_display_scale_never_changes_detector_footprint(width):
    site = [210,170,144,0,4]
    pose = [6,-3,5,1.05]
    matrix = affine(site,pose,width)
    np.testing.assert_allclose(corners(matrix,width),corners(affine(site,pose)))
    camera = dict(dx=6,dy=-3,angle=5,zoom=1.05,affine=matrix)
    crop = [0,0,width,width*3//4,420,340,288,0,4]
    assert tile(Image.new("RGB",(900,900)),crop,camera).size==(width,width*3//4)
    if width==320:
        with pytest.raises(ValueError):
            check_path("e",stationary(10),96,width)


def test_spatial_reservation_ignores_event_cadence_and_mirror():
    disks = SimpleNamespace(keys=["20120831","20120831-fast","20240510"])
    sites = np.array([[40,50,64,1,4],[43,52,64,0,2],[40,50,64,2,4]])
    values = spatial_penalty(disks,sites,{("20120831",40,50,64)})
    assert np.isinf(values[0]) and values[1]>0 and values[2]==0


def test_native_raster_pastes_mixed_sizes_at_exact_destinations(tmp_path,monkeypatch):
    import badapple_china.sun_camera_render as renderer
    monkeypatch.setattr(renderer,"SOURCE",tmp_path)
    monkeypatch.setattr(renderer,"N",2)
    image = Image.new("RGB",(256,192),"orange")
    image.save(tmp_path/"source.png")
    pose = dict(dx=0,dy=0,angle=0,zoom=1,shot=0,affine=[1,0,0,0,1,0])
    row = dict(crops=[[0,0,320,240,0,0,256,0,0],[320,0,400,60,0,0,256,0,0]],
               camera=[pose,pose],events=["obs","obs"])
    rgb,held = rasterize({"e":[row,row]},{"obs":[{"file":"source.png"}]},tmp_path)
    assert (rgb[0,0,239,319]==[255,165,0]).all()
    assert (rgb[0,1,59,399]==[255,165,0]).all()
    assert held[0,1,59,399]==image.convert("L").getpixel((0,0))
    assert held[0,1,60,399]==0


def test_layout_is_an_exclusive_experiment():
    args = ["sun-camera","all","--source-video","source.mp4","--layout"]
    assert make_parser().parse_args(args).layout
    with pytest.raises(SystemExit):
        make_parser().parse_args(args+["--ridges"])
