from badapple_china.cli import make_parser


def test_prototype_and_index_enable_d4_by_default():
    parser = make_parser()
    assert parser.parse_args(["prototype"]).augment_d4 is True
    assert parser.parse_args(["index"]).augment_d4 is True


def test_render_uses_exact_edge_match_without_cooldown():
    args = make_parser().parse_args(["render", "--source-video", "source.mp4"])
    assert args.edge_top_k == 1
    assert args.edge_cooldown_scale == 0.0
    assert args.solid_top_k == 40


def test_index_caps_descriptors_by_default():
    assert make_parser().parse_args(["index"]).max_descriptors == 500_000
