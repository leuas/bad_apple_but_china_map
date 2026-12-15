from badapple_china.cli import make_parser


def test_full_mars_render_uses_complete_source_interval(monkeypatch, tmp_path):
    from badapple_china import cli, mars

    source = tmp_path / "source.mp4"
    source.touch()
    monkeypatch.setattr(cli.sys, "argv", ["badapple-china", "mars-color", "--quadtree-static",
                                        "--full", "--source-video", str(source)])
    monkeypatch.setattr(cli, "source_frame_count", lambda path: 6543)
    calls = []
    monkeypatch.setattr(mars, "render_mars", lambda *args, **kwargs: calls.append((args, kwargs)))
    cli.main()
    (args, flags), = calls
    assert args[1] == source and args[2].name == "mars_color_quadtree_static_full.mp4"
    assert args[4:6] == (0, 6543)
    assert flags["quadtree"] and not flags["cycle_terrain"]


def test_prototype_and_index_enable_d4_by_default():
    parser = make_parser()
    assert parser.parse_args(["prototype"]).augment_d4 is True
    assert parser.parse_args(["index"]).augment_d4 is True


def test_render_uses_exact_edge_match_without_cooldown():
    args = make_parser().parse_args(["render", "--source-video", "source.mp4"])
    assert args.edge_top_k == 1
    assert args.edge_cooldown_scale == 0.0
    assert args.solid_top_k == 90


def test_index_solid_caps_and_edge_candidates_default():
    args = make_parser().parse_args(["index"])
    assert (args.dark_views, args.bright_views) == (1500, 2500)
    assert make_parser().parse_args(["render", "--source-video", "s.mp4"]).edge_candidates == 128
