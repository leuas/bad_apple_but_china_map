"""Post-render measurements from actual decoded mosaics and their source records."""

import json
import numpy as np

from .sun_diagnostics import HEIGHT, PIXELS, WIDTH, _decode
from .sun_events import D, E, V


def _records(folder):
    with (folder/"frames.jsonl").open() as stream:
        return list(map(json.loads, stream))


def natural_window(target, solar):
    """A substantial same-direction crossing, not noise near either threshold."""
    if (abs(target[-1]-target[0]) < 85 or abs(solar[-1]-solar[0]) < 20
            or (solar[0]-63)*(solar[-1]-63) >= 0 or (target[0]-128)*(target[-1]-128) >= 0
            or (solar[-1]-solar[0])*(target[-1]-target[0]) <= 0):
        return False
    return np.corrcoef(target, solar)[0,1] >= .6


def _identity(row):
    return {tuple(c[:4]):(e,*c[4:7],c[7]-row["frame"],c[8])
            for c,e in zip(row["crops"],row["events"],strict=True)}


def transitions(folder, reference):
    """Require an uninterrupted crop, with source *and* decoded output crossing."""
    rows = _records(folder)
    controls = _records(reference)
    base = [_identity(r) for r in controls]
    if rows[0]["frame"] != controls[0]["frame"] or len(rows)!=len(base):
        raise ValueError("Natural transition controls must use the identical output interval")
    successes = []
    active = {}
    done = set()
    cuts = set()
    with _decode(folder.with_suffix(".mp4")) as stream:
        for n,row in enumerate(rows):
            y = np.frombuffer(stream.read(PIXELS),np.uint8).reshape(HEIGHT,WIDTH)
            new = {}
            for (box, identity), t, s in zip(_identity(row).items(),row["target_luma"],row["luma"],strict=True):
                l,top,r,b = box
                key = (box,identity)
                series = active.get(key,[])
                if n and box in base[n-1] and box in base[n] and base[n-1][box]!=base[n][box] and series:
                    cuts.add((n,box))
                observed = float((y[top+1:b-1,l+1:r-1].mean()-16)*255/219)
                series.append((t,s,observed))
                new[key] = series
                if key in done or len(series)<5:
                    continue
                for length in range(5,min(20,len(series))+1):
                    if abs(t-series[-length][0]) < 85 or abs(s-series[-length][1]) < 20:
                        continue
                    target,source,decoded = np.array(series[-length:]).T
                    if natural_window(target,source) and natural_window(target,decoded):
                        successes.append(dict(frame=row["frame"], box=box, event=identity[0],
                            target=target.tolist(), source=source.tolist(), decoded=decoded.round(2).tolist(),
                            baseline_cut=any((i,box) in cuts for i in range(n-length+2,n+1))))
                        done.add(key)
                        break
            active = new
    return dict(successes=successes, count=len(successes), matched_baseline_cuts=sum(r["baseline_cut"] for r in successes),
                baseline_cuts_now_held=len(cuts), reference=reference.name,
                definition="One per uninterrupted box/clock. 5-20 frames, target crosses 128 with >=85 Y change; "
                           "source sample and decoded tile both cross 63 with >=20 Y change in same direction, "
                           "both correlations >=0.60. Baseline cuts now held are descriptive, not causal.")


def _load(path):
    return json.loads(path.read_text())


def _pct(value):
    return f"{100*value:.2f}%"


def speed_profile(folder):
    """Descriptor velocities on exactly the same support as score_playback."""
    samples = []
    for row in _records(folder):
        if "flow_continues" not in row:
            continue
        for held, (tx, ty, tc, sx, sy, sc) in zip(row["flow_continues"], row["flow"], strict=True):
            t, s = np.hypot(tx,ty), np.hypot(sx,sy)
            if held and min(tc,sc) >= .1 and min(t,s) >= .05:
                samples.append((t,s,(tx*sx+ty*sy)/(t*s)))
    if not samples:
        return {}
    t, s, cosine = np.asarray(samples).T
    return dict(mean_target=float(t.mean()), mean_solar=float(s.mean()),
                median_target=float(np.median(t)), median_solar=float(np.median(s)),
                within_45=float((cosine>=np.sqrt(.5)).mean()))


def report():
    modes = [E/"baseline", *(E/k for k in ("e1","e2","e3","e4_short","e4")), *(V/k for k in ("a","b","c"))]
    rows = {}
    for folder in modes:
        name = folder.name
        m = _load(folder/"visual.json")
        summary = _load((D if name=="baseline" else folder)/"summary.json")
        counts = m["figure_reuse"]
        top = max((c["top_cell_share"]*c["area_share"],k,c["cells"][0]["x"],c["cells"][0]["y"])
                  for k,c in counts.items() if c["pixel_frames"])
        by_region = m["temporal"]["by_region"]
        rows[name] = dict(interval=m["interval"], mean_iou=m["manifest_means"]["light_iou"],
            mean_edge=m["manifest_means"]["edge_error"], decoded=m["decoded"],
            pure_figure_zoom=m["tile_sizes"]["pure_figure_zoom_gt_1_25_share"],
            top_figure_cell=top, figure_by_event={k:c["area_share"] for k,c in counts.items()},
            area_by_event={k:c["area_share"] for k,c in m["source_reuse"].items()},
            continuity={k:r["by_transition"]["continuation"]["change_share"] for k,r in by_region.items()},
            temporal={k:m["temporal"][k] for k in ("switch_rate","grid_change_rate","even_odd_motion_ratio")},
            weighted_run=m["temporal"]["area_weighted_runs"]["mean_frames"], flow=summary.get("flow"),
            render_seconds=summary["render_seconds"], index_seconds=summary["index_seconds"],
            peak_rss=summary["python_peak_rss_bytes"])
        if name in ("a","b","c","e4","e4_short"):
            rows[name]["speeds"] = speed_profile(folder)
            ref = E/("e4" if name in ("c","e4") else "e4_short")
            result = transitions(folder,ref)
            (folder/"transitions.json").write_text(json.dumps(result,indent=2))
            rows[name]["transitions"] = {k:v for k,v in result.items() if k!="successes"}
    survey = _load(E/"survey.json")
    (V/"results.json").write_text(json.dumps(rows,indent=2))
    text = [
        "# 金色太阳人物 · V3-E 与 V4",
        "[四宫格](comparison.mp4) · [E4](../sun_v3_e/e4.mp4) · [V4-C](c.mp4) · [诊断](flow_diagnostic.mp4)",
        "", "建议先看无 HUD 的 [E4](../sun_v3_e/e4_main.mp4) 和 [V4-C](c_main.mp4)，再核对运动诊断。",
        "", "原片 900–1049 帧。短测 932–955 帧，除 E1 原样复用 D 外，另起网格与观测时钟。"
        "V4-A、B 只与 E4_short 比较。",
        "## 人物、清晰度与运动来源",
        "|模式|帧数|人物 IoU|边缘错|人物放大 >1.25×|最大源区|内部连续贡献|轮廓连续贡献|背景连续贡献|",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for key,r in rows.items():
        metrics = [r["mean_iou"],r["mean_edge"],r["pure_figure_zoom"],r["top_figure_cell"][0],
                   *(r["continuity"][k] for k in ("figure","mixed","background"))]
        text.append(f"|{key}|{r['interval'][1]-r['interval'][0]}|"+"|".join(map(_pct,metrics))+"|")
    text += ["", "IoU 和边缘沿用 D 编码前口径。其余来自解码 Y 和清单；剔除前后两帧拼缝，按当前格分类。"
             "最大源区按事件及归一化 160×80 中心网格统计，仅计纯人物。亮度变化贡献不是物理因果分解。",
             "## 运动匹配", "|模式|有效对数|覆盖|余弦|角误差|速度误差 px/帧|邻域余弦|自然过渡|",
             "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for k in ("e4_short","a","b","e4","c"):
        f = rows[k]["flow"]
        text.append(f"|{k}|{f['pairs']}|{_pct(f['coverage'])}|{f['cosine']:.3f}|{f['angle_deg']:.2f}°|"
                    f"{f['speed_mae_px']:.2f}|{f['neighbor_cosine']:.3f}|{rows[k]['transitions']['count']}|")
    speeds = rows["c"]["speeds"]
    text += ["",f"V4-C 有效对中原画平均 {speeds['mean_target']:.2f} px/帧，太阳 {speeds['mean_solar']:.2f} px/帧。"
             f"夹角 ≤45° 占 {_pct(speeds['within_45'])}。V4-B 短测自然过渡 {rows['b']['transitions']['count']} 处，"
             f"五秒 V4-C 中为 {rows['c']['transitions']['count']} 处。",
             "","方向只计连续三帧、双方置信度 ≥0.1、速度 ≥0.05 px/帧的格子。覆盖的分母是有可信运动的原画格子。"
             "邻域为相同尺寸右侧或下方同时有效的太阳格子。测得的是图像平面表观运动，不是物质真实速度。"
             "没有减去太阳自转；没有配准、扭曲、调色、倒放或插帧。转场明细见各目录 transitions.json。",
             "", "## 连续性与资源", "|模式|切换|布局变化|面积加权平均帧数|奇偶比|索引秒|渲染秒|峰值 GiB|",
             "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for k,r in rows.items():
        t = r["temporal"]
        text.append(f"|{k}|{_pct(t['switch_rate'])}|{_pct(t['grid_change_rate'])}|{r['weighted_run']:.2f}|"
                    f"{t['even_odd_motion_ratio']:.2f}|{r['index_seconds']:.1f}|{r['render_seconds']:.1f}|"
                    f"{r['peak_rss']/2**30:.2f}|")
    text += ["", "峰值为 Python RSS，不含独立 FFmpeg。计时含并发运行，不是独占性能基准。面积加权以每段格子内部像素数为权重。",
             "", "## 素材与可复核性",
             "NASA / SDO / AIA 171 Å 极紫外伪彩色，来自 Helioviewer。"
             "E1 精确重放 D 的裁切与观测；E2 多日期 288 秒，E3 单日期 144 秒，均缩至 1024。"
             "E4/V4 使用 2048，两个事件 72 秒，三个 144 秒。各日期时间窗口不同，非严格单变量实验。",
             f"新增缓存 JPEG {survey['jpeg_bytes']:,} 字节（不含 HTTP 开销和失败重试）。"
             "每版含 catalog.json、frames.jsonl、summary.json、visual.json、verification.json，"
             "采样热图路径在 visual.json 的 source_reuse。详表见 results.json。"]
    (V/"report.md").write_text("\n".join(text)+"\n")
