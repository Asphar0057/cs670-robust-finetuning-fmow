"""Build the 24 x 36 in conference poster (poster/poster.html -> poster/poster.pdf).

Every CLIP number is read from the CSV/JSON assets in report/ and out/results/,
so the poster stays in sync with the analysis. DINOv2 numbers are quoted from
Arjun's results (same values as the README comparison table).

    python poster/make_poster.py            # writes poster/poster.html
    then print it to PDF with headless Chrome (see poster/README.md)
"""
import csv
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REP = ROOT / "report"
OUT = ROOT / "poster"
REPO_URL = "https://github.com/Asphar0057/cs670-robust-finetuning-fmow"


def rows(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def f1(x):
    return f"{float(x):.1f}"


# ---------------------------------------------------------------- data
main = {(r["family"], r["alpha"], r["alpha_chosen_on"]): r for r in rows(REP / "main_table.csv")}
M = {
    "zs": main[("zeroshot", "", "")],
    "lp": main[("linprobe", "", "")],
    "ft": main[("ft_zs", "", "")],
    "lpft": main[("lpft", "", "")],
    "wlp": main[("wise_lp", "0.8", "ID val")],
    "wzs_ood": main[("wise_zs", "0.8", "OOD val")],
    "rand": main[("ft_rand", "", "")],
}
sweep = rows(ROOT / "out" / "results" / "wise_sweep.csv")
region = rows(REP / "by_region_id_vs_ood.csv")
diag = {r["family"]: r for r in rows(REP / "africa_diagnosis.csv")}
nums = json.load(open(REP / "report_numbers.json"))
af = nums["africa"]
year = {(r["family"], r["year"]): r for r in rows(REP / "by_year_all_splits.csv")}

# DINOv2 half (Arjun Sreedar's results; same protocol, quoted not recomputed)
DINO = {
    "ft": ("70.3", "64.4", "44.5"),
    "lpft": ("69.0", "61.6", "41.3"),
    "wlp": ("69.1", "61.7", "41.5"),
    "lp": ("45.2", "40.0", "–"),
}

ft_reg = {r["region"]: (float(r["acc"])) for r in region
          if r["family"] == "ft_zs" and r["split"] == "id_test"}
ft_reg_ood = {r["region"]: float(r["acc"]) for r in region
              if r["family"] == "ft_zs" and r["split"] == "test"}
regions = sorted(ft_reg, key=lambda k: ft_reg_ood[k] - ft_reg[k])  # biggest drop first

ft_ood, lpft_ood = float(M["ft"]["ood_test"]), float(M["lpft"]["ood_test"])
wlp_ood = float(M["wlp"]["ood_test"])
af_drop = ft_reg["Africa"] - ft_reg_ood["Africa"]

# ---------------------------------------------------------------- palette
INK, INK2, INK3, RULE, FAINT = "#141414", "#5a5a5a", "#8f8f8f", "#e6e6e6", "#d4d4d4"
BLUE, ORANGE = "#1b64be", "#e8602a"
SANS = "Inter, 'Helvetica Neue', Arial, sans-serif"
MONO = "'JetBrains Mono', Consolas, monospace"


def text(x, y, s, size=24, fill=INK2, anchor="start", weight=400, family=SANS, extra=""):
    return (f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" fill="{fill}" '
            f'text-anchor="{anchor}" font-weight="{weight}" font-family="{family}" {extra}>{s}</text>')


# ---------------------------------------------------------------- chart: WiSE sweep
def wise_chart(W=1000, H=500):
    l, r, t, b = 108, 36, 24, 92
    x0, x1, y0, y1 = 0.0, 1.0, 20.0, 64.0
    X = lambda a: l + (a - x0) / (x1 - x0) * (W - l - r)
    Y = lambda v: t + (y1 - v) / (y1 - y0) * (H - t - b)
    o = [f'<svg viewBox="0 0 {W} {H}" width="{W}" height="{H}" role="img" '
         f'aria-label="WiSE-FT OOD accuracy versus mixing weight alpha">']
    for v in range(20, 65, 10):
        o.append(f'<line x1="{l}" x2="{W-r}" y1="{Y(v):.1f}" y2="{Y(v):.1f}" stroke="{RULE}" stroke-width="1.5"/>')
        o.append(text(l - 18, Y(v) + 8, v, 22, INK3, "end", family=MONO))
    for a in (0, .2, .4, .6, .8, 1):
        o.append(text(X(a), H - b + 40, f"{a:g}", 22, INK3, "middle", family=MONO))
    o.append(text((l + W - r) / 2, H - 14, "mixing weight α   (0 = start point θ₀,  1 = fine-tuned)", 24, INK2, "middle"))
    o.append(text(4, t + (H - t - b) / 2, "OOD test accuracy (%)", 24, INK2, "middle",
                  extra=f'transform="rotate(-90 4 {t + (H - t - b) / 2:.1f})" dominant-baseline="hanging"'))
    # FT reference
    o.append(f'<line x1="{l}" x2="{W-r}" y1="{Y(ft_ood):.1f}" y2="{Y(ft_ood):.1f}" stroke="{INK3}" stroke-width="2" stroke-dasharray="8 8"/>')
    o.append(text(l + 10, Y(ft_ood) - 12, f"plain FT  {ft_ood:.1f}", 22, INK2, family=MONO))
    series = [("zs", BLUE, "from zero-shot"), ("lp", INK, "from linear probe")]
    for fam, col, _ in series:
        pts = sorted(((float(s["alpha"]), 100 * float(s["acc_test"])) for s in sweep if s["family"] == fam))
        path = " ".join(f"{'M' if i == 0 else 'L'}{X(a):.1f},{Y(v):.1f}" for i, (a, v) in enumerate(pts))
        o.append(f'<path d="{path}" fill="none" stroke="{col}" stroke-width="4" stroke-linejoin="round"/>')
        for a, v in pts:
            o.append(f'<circle cx="{X(a):.1f}" cy="{Y(v):.1f}" r="9" fill="{col}" stroke="#fff" stroke-width="3"/>')
    zs0 = next(100 * float(s["acc_test"]) for s in sweep if s["family"] == "zs" and float(s["alpha"]) == 0)
    lp0 = next(100 * float(s["acc_test"]) for s in sweep if s["family"] == "lp" and float(s["alpha"]) == 0)
    o.append(text(X(0) + 24, Y(zs0) + 8, "θ₀ = zero-shot head", 24, BLUE, weight=600))
    o.append(text(X(0) + 6, Y(55.3), "θ₀ = linear probe", 24, INK, weight=600))
    # bulge annotation
    pk = float(M["wzs_ood"]["ood_test"])
    o.append(f'<circle cx="{X(.8):.1f}" cy="{Y(pk):.1f}" r="18" fill="none" stroke="{BLUE}" stroke-width="2"/>')
    o.append(text(X(.8) - 26, Y(pk) - 26, f"α = 0.8 → {pk:.1f}", 22, BLUE, "end", 600, MONO))
    o.append("</svg>")
    return "\n".join(o)


# ---------------------------------------------------------------- chart: region dumbbell
def region_chart(W=1000):
    rowh, t = 80, 64
    H = t + rowh * len(regions) + 30
    l, r = 170, 130
    x0, x1 = 30, 85
    X = lambda v: l + (v - x0) / (x1 - x0) * (W - l - r)
    o = [f'<svg viewBox="0 0 {W} {H}" width="{W}" height="{H}" role="img" '
         f'aria-label="Fine-tuned CLIP accuracy by region, ID test versus OOD test">']
    for v in range(30, 90, 10):
        o.append(f'<line x1="{X(v):.1f}" x2="{X(v):.1f}" y1="{t-14}" y2="{H-30}" stroke="{RULE}" stroke-width="1.5"/>')
        o.append(text(X(v), t - 30, f"{v}%", 22, INK3, "middle", family=MONO))
    o.append(text(W, t - 30, "drop", 22, INK3, "end", family=MONO))
    for i, reg in enumerate(regions):
        y = t + rowh * i + rowh / 2
        a, b_ = ft_reg[reg], ft_reg_ood[reg]
        hot = reg == "Africa"
        col = ORANGE if hot else INK
        o.append(text(0, y + 9, reg, 28, INK if hot else INK2, weight=600 if hot else 400))
        o.append(f'<line x1="{X(a):.1f}" x2="{X(b_):.1f}" y1="{y}" y2="{y}" stroke="{ORANGE if hot else FAINT}" stroke-width="{7 if hot else 5}" stroke-linecap="round"/>')
        o.append(f'<circle cx="{X(a):.1f}" cy="{y}" r="11" fill="#fff" stroke="{col}" stroke-width="4"/>')
        o.append(f'<circle cx="{X(b_):.1f}" cy="{y}" r="12" fill="{col}" stroke="#fff" stroke-width="3"/>')
        o.append(text(W, y + 9, f"−{a - b_:.1f}", 28, INK if hot else INK2, "end", 600 if hot else 400, MONO))
    o.append("</svg>")
    return "\n".join(o)


# ---------------------------------------------------------------- chart: label-shift bars
def class_bars(title, d, W=470):
    items = list(d.items())[:5]
    rowh, t = 66, 8
    H = t + rowh * len(items)
    o = [f'<svg viewBox="0 0 {W} {H}" width="{W}" height="{H}" role="img" aria-label="{title}">']
    for i, (cls, pct) in enumerate(items):
        y = t + rowh * i
        col = ORANGE if cls == "single-unit residential" else (INK if cls == "place of worship" else FAINT)
        tc = INK if col != FAINT else INK2
        o.append(text(0, y + 26, cls, 24, tc, weight=600 if col != FAINT else 400))
        bw = max(6, pct / 40 * (W - 90))
        o.append(f'<rect x="0" y="{y + 40}" width="{bw:.1f}" height="16" rx="4" fill="{col}"/>')
        o.append(text(bw + 12, y + 55, f"{pct:.0f}%", 22, tc, family=MONO))
    o.append("</svg>")
    return "\n".join(o)


# ---------------------------------------------------------------- QR code
def qr_svg(url, size=220):
    try:
        import qrcode
    except ImportError:
        return ""
    q = qrcode.QRCode(border=0, error_correction=qrcode.constants.ERROR_CORRECT_M)
    q.add_data(url)
    q.make(fit=True)
    m = q.get_matrix()
    n = len(m)
    path = "".join(f"M{x},{y}h1v1h-1z" for y, row in enumerate(m) for x, v in enumerate(row) if v)
    return (f'<svg viewBox="0 0 {n} {n}" width="{size}" height="{size}" shape-rendering="crispEdges">'
            f'<path d="{path}" fill="{INK}"/></svg>')


# ---------------------------------------------------------------- tables
def pm(r, k):
    s = r.get(k + "_std", "")
    v = f1(r[k])
    return v + (f'<span class="pm">±{float(s):.1f}</span>' if s else "")


main_rows = [
    ("Zero-shot", M["zs"], ""),
    ("Linear probe (LP)", M["lp"], ""),
    ("Fine-tune (FT)", M["ft"], "hl"),
    ("LP-FT", M["lpft"], ""),
    ("WiSE-FT (LP start, α .8)", M["wlp"], ""),
    ("FT · random head", M["rand"], "muted"),
]
cols = ["id_test", "ood_test", "ood_worst_region", "ood_worst_year"]
best = {c: max(float(r[c]) for _, r, _ in main_rows) for c in cols}


def main_table():
    h = ['<table class="t"><thead><tr><th>Method</th><th>ID</th><th>OOD</th>'
         '<th>Worst region</th><th>Worst yr</th></tr></thead><tbody>']
    for name, r, cls in main_rows:
        cells = "".join(
            f'<td class="{"b" if abs(float(r[c]) - best[c]) < 1e-9 else ""}">{pm(r, c)}</td>' for c in cols)
        h.append(f'<tr class="{cls}"><td>{name}</td>{cells}</tr>')
    h.append("</tbody></table>")
    return "".join(h)


def vs_table():
    rws = [("FT", "ft"), ("LP-FT", "lpft"), ("WiSE-FT (LP start)", "wlp")]
    h = ['<table class="t vs"><thead><tr><th></th><th colspan="3" class="grp clip">CLIP ViT-B/16</th>'
         '<th class="gap"></th><th colspan="3" class="grp">DINOv2 ViT-B/14</th></tr>'
         '<tr><th>Method</th><th>ID</th><th>OOD</th><th>Africa</th><th class="gap"></th>'
         '<th>ID</th><th>OOD</th><th>Africa</th></tr></thead><tbody>']
    for name, k in rws:
        c = M[k]
        d = DINO[k]
        h.append(f'<tr><td>{name}</td><td>{f1(c["id_test"])}</td><td>{f1(c["ood_test"])}</td>'
                 f'<td>{f1(c["ood_worst_region"])}</td><td class="gap"></td>'
                 f'<td>{d[0]}</td><td>{d[1]}</td><td>{d[2]}</td></tr>')
    h.append("</tbody></table>")
    return "".join(h)


# ---------------------------------------------------------------- page
ft_sur_af = float(diag["ft_zs"]["sur_acc_africa"])
ft_sur_else = float(diag["ft_zs"]["sur_acc_elsewhere"])
ft_sur_pow = float(diag["ft_zs"]["sur_to_pow_africa"])
lp_sur_af = float(diag["linprobe"]["sur_acc_africa"])
y16 = float(year[("ft_zs", "2016")]["acc"])
y17 = float(year[("ft_zs", "2017")]["acc"])
tr_share = af["train_region_share_pct"]["Africa"]
te_share = af["ood_test_region_share_pct"]["Africa"]
gain_wlp = wlp_ood - lpft_ood

html = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<title>Robust Fine-Tuning Poster</title>
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=Instrument+Serif:ital@0;1&family=Inter:wght@300;400;500;600;700&family=JetBrains+Mono:wght@400;500;600&display=block" rel="stylesheet">
<style>
@page {{ size: 24in 36in; margin: 0; }}
:root {{ --ink:{INK}; --ink2:{INK2}; --ink3:{INK3}; --rule:{RULE}; --blue:{BLUE}; --orange:{ORANGE}; }}
* {{ box-sizing: border-box; }}
html, body {{ margin:0; padding:0; background:#fff; color:var(--ink);
  -webkit-print-color-adjust: exact; print-color-adjust: exact; }}
body {{ font-family:{SANS}; }}
.t, .hero, svg, .callout {{ font-feature-settings:"tnum" 1; }}
.poster {{ width:2304px; height:3456px; padding:120px 140px 96px; display:flex; flex-direction:column; overflow:hidden; }}
.mono {{ font-family:{MONO}; }}
.kicker {{ display:flex; justify-content:space-between; font-family:{MONO}; font-size:25px; letter-spacing:.16em;
  text-transform:uppercase; color:var(--ink3); padding-bottom:30px; border-bottom:2px solid var(--ink); }}
.kicker b {{ color:var(--ink); font-weight:600; }}
.head {{ display:grid; grid-template-columns:auto 1fr auto; align-items:end; gap:72px; padding-top:56px; }}
h1 {{ font-family:'Instrument Serif', Georgia, serif; font-weight:400; font-size:140px; line-height:.95;
  letter-spacing:-.018em; margin:0; }}
h1 em {{ color:var(--blue); }}
.thesis {{ font-size:31px; line-height:1.42; font-weight:300; color:var(--ink2); margin:0; }}
.thesis strong {{ color:var(--ink); font-weight:500; }}
.authors {{ margin-top:34px; font-size:31px; font-weight:500; display:flex; gap:56px; }}
.authors span {{ display:block; font-family:{MONO}; font-weight:400; font-size:22px; letter-spacing:.08em;
  text-transform:uppercase; color:var(--ink3); margin-top:8px; }}
.qr {{ text-align:right; flex:none; }}
.qr .cap {{ font-family:{MONO}; font-size:20px; color:var(--ink3); letter-spacing:.06em; margin-top:16px; line-height:1.5; }}

.hero {{ display:grid; grid-template-columns:repeat(4,1fr); gap:56px; margin-top:52px; }}
.hero > div {{ border-top:2px solid var(--ink); padding-top:26px; }}
.hero .n {{ font-family:'Instrument Serif', Georgia, serif; font-size:116px; line-height:1; letter-spacing:-.02em; }}
.hero .n small {{ font-size:.5em; color:var(--ink3); margin-left:6px; }}
.hero .c {{ font-size:26px; line-height:1.4; color:var(--ink2); margin-top:12px; }}
.hero .c b {{ color:var(--ink); font-weight:600; }}

.body {{ display:grid; grid-template-columns:1fr 1fr; column-gap:136px; margin-top:62px; flex:1; }}
.col > section + section {{ margin-top:48px; }}
h2 {{ font-family:'Instrument Serif', Georgia, serif; font-weight:400; font-size:60px; line-height:1; margin:0 0 22px;
  display:flex; align-items:baseline; gap:26px; letter-spacing:-.01em; }}
h2 .num {{ font-family:{MONO}; font-size:24px; color:var(--blue); letter-spacing:.1em; font-weight:500; transform:translateY(-10px); }}
p, li {{ font-size:28px; line-height:1.44; color:var(--ink2); margin:0; }}
p + p {{ margin-top:18px; }}
p b, li b {{ color:var(--ink); font-weight:600; }}
.meta {{ display:grid; grid-template-columns:auto 1fr; column-gap:36px; row-gap:10px; margin-top:22px;
  font-size:26px; line-height:1.4; color:var(--ink2); }}
.meta dt {{ font-family:{MONO}; font-size:21px; letter-spacing:.1em; text-transform:uppercase; color:var(--ink3); padding-top:5px; }}
.meta dd {{ margin:0; }}
.eq {{ font-family:'Instrument Serif', Georgia, serif; font-size:44px; color:var(--ink); margin:0 0 4px; }}
.eq i {{ color:var(--blue); }}

.t {{ width:100%; border-collapse:collapse; font-size:27px; }}
.t th {{ font-family:{MONO}; font-weight:500; font-size:20px; letter-spacing:.1em; text-transform:uppercase; color:var(--ink3);
  text-align:right; padding:0 0 16px 22px; border-bottom:2px solid var(--ink); vertical-align:bottom; }}
.t th:first-child, .t td:first-child {{ text-align:left; }}
.t td {{ text-align:right; padding:12px 0 12px 14px; border-bottom:1.5px solid var(--rule); color:var(--ink); white-space:nowrap; }}
.t td.b {{ font-weight:700; }}
.t .pm {{ font-size:.62em; color:var(--ink3); margin-left:6px; font-weight:400; }}
.t tr.hl td {{ background:#f4f7fc; }}
.t tr.hl td:first-child {{ box-shadow: inset 5px 0 0 var(--blue); padding-left:18px; }}
.t tr.muted td {{ color:var(--ink3); }}
.t.vs th.grp {{ text-align:center; color:var(--ink); padding-bottom:10px; border-bottom:1.5px solid var(--rule); }}
.t.vs th.grp.clip {{ color:var(--blue); }}
.t.vs .gap {{ width:44px; border-bottom:none; }}
.note {{ font-size:23px; line-height:1.45; color:var(--ink3); margin-top:18px; }}
.fig {{ margin-top:20px; }}
.fig svg {{ display:block; max-width:100%; height:auto; }}
.legend {{ display:flex; gap:40px; font-size:23px; color:var(--ink2); margin-top:4px; align-items:center; }}
.legend i {{ display:inline-block; width:22px; height:22px; border-radius:50%; vertical-align:-3px; margin-right:12px; }}
.shift {{ display:grid; grid-template-columns:1fr 1fr; gap:60px; margin-top:26px; }}
.shift h3 {{ font-family:{MONO}; font-weight:500; font-size:21px; letter-spacing:.1em; text-transform:uppercase; color:var(--ink3);
  margin:0 0 14px; padding-bottom:14px; border-bottom:1.5px solid var(--rule); }}
.callout {{ display:grid; grid-template-columns:auto 1fr; gap:44px; align-items:center; margin-top:28px;
  padding:26px 0; border-top:2px solid var(--ink); border-bottom:1.5px solid var(--rule); }}
.callout .n {{ font-family:'Instrument Serif', Georgia, serif; font-size:136px; line-height:.9; color:var(--orange); }}
.callout p {{ font-size:27px; }}
ol.take {{ list-style:none; padding:0; margin:0; counter-reset:k; }}
ol.take li {{ counter-increment:k; display:grid; grid-template-columns:62px 1fr; padding:16px 0; border-top:1.5px solid var(--rule); }}
ol.take li:first-child {{ border-top:2px solid var(--ink); }}
ol.take li::before {{ content:counter(k, decimal-leading-zero); font-family:{MONO}; font-size:22px; color:var(--blue); padding-top:7px; }}
footer {{ display:flex; justify-content:space-between; gap:80px; border-top:2px solid var(--ink); padding-top:22px; margin-top:40px;
  font-size:20px; line-height:1.55; color:var(--ink3); }}
footer .refs {{ max-width:1500px; }}
footer .mono {{ white-space:nowrap; }}
</style></head>
<body><div class="poster">

<div class="kicker"><span><b>CS 670</b> &nbsp;·&nbsp; Final Project</span><span>FMoW-WILDS &nbsp;·&nbsp; satellite distribution shift</span></div>

<div class="head">
  <h1>Does robust<br>fine-tuning transfer<br><em>beyond CLIP?</em></h1>
  <div>
    <p class="thesis">We test WiSE-FT and LP-FT under <strong>real geographic and temporal shift</strong>, on CLIP and on a
    self-supervised backbone with no zero-shot head (DINOv2). <strong>Neither method beats plain fine-tuning on either
    backbone</strong>, and the largest failure comes from the data, not the model.</p>
    <div class="authors"><div>Parthav Elangovan<span>CLIP ViT-B/16</span></div><div>Arjun Sreedar<span>DINOv2 ViT-B/14</span></div></div>
  </div>
  <div class="qr">{qr_svg(REPO_URL, 200)}<div class="cap">code · predictions<br>every number</div></div>
</div>

<div class="hero">
  <div><div class="n">−{af_drop:.0f}<small>pts</small></div><div class="c">CLIP FT accuracy on <b>Africa</b>, ID → OOD
  ({ft_reg['Africa']:.1f} → {ft_reg_ood['Africa']:.1f}). Europe loses only {ft_reg['Europe'] - ft_reg_ood['Europe']:.1f}.</div></div>
  <div><div class="n">{tr_share:.0f}→{te_share:.0f}<small>%</small></div><div class="c">Africa's share of images, <b>train → OOD test</b>.
  The region is rare when learned, common when tested.</div></div>
  <div><div class="n">−{ft_ood - lpft_ood:.1f}</div><div class="c"><b>LP-FT vs. FT</b> on OOD test (CLIP).
  DINOv2 shows the same sign: −{float(DINO['ft'][1]) - float(DINO['lpft'][1]):.1f}.</div></div>
  <div><div class="n">+{gain_wlp:.1f}</div><div class="c"><b>WiSE-FT</b> over LP-FT on OOD (CLIP, α = 0.8) —
  enough to tie plain FT, not beat it.</div></div>
</div>

<div class="body">
<div class="col">

<section>
  <h2><span class="num">01</span>Setup</h2>
  <div class="eq">θ<sub>α</sub> = (1 − <i>α</i>) · θ<sub>0</sub> + <i>α</i> · θ<sub>FT</sub></div>
  <p style="font-size:25px">WiSE-FT averages the weights of a start point θ₀ (zero-shot head, or a linear probe, which DINOv2 can also use) and the fine-tuned model.</p>
  <dl class="meta">
    <dt>Data</dt><dd>FMoW-WILDS · 62 classes · 5 regions · ID 2002–12 → OOD 2016–17</dd>
    <dt>Methods</dt><dd>zero-shot · linear probe · FT · LP-FT · WiSE-FT</dd>
    <dt>Recipe</dt><dd>76,863 images · 5 epochs · AdamW · batch 128 · <b>3 seeds</b></dd>
    <dt>Selection</dt><dd>lr and α picked on <b>ID val</b>; nothing tuned on OOD test</dd>
  </dl>
</section>

<section>
  <h2><span class="num">02</span>CLIP results</h2>
  {main_table()}
  <p class="note">Test accuracy %, mean ± std over 3 seeds. Worst region = Africa, worst year = 2017. ZS / LP / FT match published numbers within 1 pt.</p>
</section>

<section>
  <h2><span class="num">03</span>The WiSE-FT bulge is small</h2>
  <div class="fig">{wise_chart()}</div>
  <p style="margin-top:16px">+{float(M['wzs_ood']['ood_test']) - ft_ood:.1f} OOD at α = 0.8 from the zero-shot start, but <b>only OOD-val selection finds it</b>; ID val picks α = 1 (plain FT).
  The <b>text head matters</b>: a random head costs {ft_ood - float(M['rand']['ood_test']):.1f} pts OOD.</p>
</section>

<section>
  <h2><span class="num">06</span>CLIP vs. DINOv2</h2>
  {vs_table()}
  <p class="note">Identical protocol and lr grid on both halves; 3e-5 won for every method.</p>
</section>

</div>
<div class="col">

<section>
  <h2><span class="num">04</span>Where the drift lives</h2>
  <p>Fine-tuned CLIP, accuracy by region. Shift is overwhelmingly <b>geographic</b>.</p>
  <div class="fig">{region_chart()}</div>
  <div class="legend"><span><i style="border:4px solid {INK};background:#fff"></i>ID test · 2002–12</span>
  <span><i style="background:{INK}"></i>OOD test · 2016–17</span></div>
  <p style="margin-top:22px">By year: OOD accuracy falls {y16:.1f} → {y17:.1f} from 2016 to 2017, largely because
  Africa's share jumps from {af['ood_africa_share_by_year_pct']['2016']:.0f}% to {af['ood_africa_share_by_year_pct']['2017']:.0f}%.</p>
</section>

<section>
  <h2><span class="num">05</span>It is label shift</h2>
  <p>What “Africa” means changes between splits: mostly <b>places of worship</b> in training,
  mostly <b style="color:{ORANGE}">single-unit homes</b> at test time.</p>
  <div class="shift">
    <div><h3>Africa · train</h3>{class_bars("Top classes, Africa, train", af['train_africa_top_classes_pct'])}</div>
    <div><h3>Africa · OOD test</h3>{class_bars("Top classes, Africa, OOD test", af['ood_test_africa_top_classes_pct'])}</div>
  </div>
  <div class="callout"><div class="n">{ft_sur_af:.0f}%</div>
  <p>of African single-unit homes are classified correctly by FT ({ft_sur_else:.0f}% elsewhere);
  <b>{ft_sur_pow:.0f}%</b> are called “place of worship”. The frozen linear probe already fails ({lp_sur_af:.0f}%),
  so fine-tuning does not create the error — and <b>no robust method fixes it</b>.</p></div>
</section>


<section>
  <h2><span class="num">07</span>Takeaways</h2>
  <ol class="take">
    <li><p><b>Robust fine-tuning does not transfer as a win.</b> LP-FT is below FT for both backbones; WiSE-FT at best ties FT.</p></li>
    <li><p><b>The weight-space bulge is CLIP-flavoured.</b> WiSE-FT recovers +{gain_wlp:.1f} OOD for CLIP, only +{float(DINO['wlp'][1]) - float(DINO['lpft'][1]):.1f} for DINOv2.</p></li>
    <li><p><b>Both backbones fail the same way</b> on African homes — a data problem (label shift), not a pretraining one.</p></li>
    <li><p><b>Selection is part of the method.</b> From the zero-shot start, WiSE-FT only helps if α is tuned on OOD data.</p></li>
  </ol>
</section>

</div>
</div>

<footer>
  <div class="refs">Radford et al., CLIP, ICML ’21 · Wortsman et al., WiSE-FT, CVPR ’22 · Kumar et al., LP-FT, ICLR ’22 ·
  Goyal et al., FLYP, CVPR ’23 · Oquab et al., DINOv2, TMLR ’24 · Christie et al., FMoW, CVPR ’18 · Koh et al., WILDS, ICML ’21</div>
  <div class="mono">{REPO_URL.replace('https://', '')}</div>
</footer>

</div></body></html>
"""

OUT.mkdir(exist_ok=True)
(OUT / "poster.html").write_text(html, encoding="utf-8")
print("wrote", OUT / "poster.html")
