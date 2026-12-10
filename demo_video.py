# demo_video.py - the Tarazu demo video, built only from the real run: the real photos (Wikimedia Commons, Kaggle test split), the run's own
# result cards, and the numbers read from the run files. Silent, 1280x720, H.264. Also writes a poster frame and one check frame per scene.
# Use: python -P demo_video.py --lane D:/iqoo_lane --out <dir for demo.mp4 + poster.jpg> --check <dir> --ffmpeg <ffmpeg.exe> --hand <Caveat.ttf>
import argparse, csv, json, os, random, subprocess
from PIL import Image, ImageDraw, ImageFont, ImageFilter, ImageEnhance, ImageChops

ap = argparse.ArgumentParser()
ap.add_argument("--lane", required=True); ap.add_argument("--out", required=True); ap.add_argument("--check", required=True)
ap.add_argument("--ffmpeg", required=True); ap.add_argument("--hand", required=True); ap.add_argument("--fps", type=int, default=25)
a = ap.parse_args()
L = a.lane; os.makedirs(a.out, exist_ok=True); os.makedirs(a.check, exist_ok=True)
W, H, FPS = 1280, 720, a.fps
INK, BLUE, RED, HIL = (30, 28, 26), (26, 58, 138), (186, 34, 30), (255, 222, 88)
GEO, GEOB, GEOI = "C:/Windows/Fonts/georgia.ttf", "C:/Windows/Fonts/georgiab.ttf", "C:/Windows/Fonts/georgiai.ttf"

def font(path, size, var=None):
    f = ImageFont.truetype(path, size)
    if var:
        try: f.set_variation_by_name(var)
        except Exception: pass
    return f
def serif(sz): return font(GEO, sz)
def serifb(sz): return font(GEOB, sz)
def serifi(sz): return font(GEOI, sz)
def handf(sz): return font(a.hand, sz, "Bold")

# ---- the real inputs and the run's own outputs
pr = json.load(open(os.path.join(L, "runs/produce/results.json"), encoding="utf-8"))
def scale_score(path, kind):
    rows = list(csv.DictReader(open(path, encoding="utf-8")))
    dig = lambda v: "".join(ch for ch in v if ch.isdigit())
    ok = 0
    for r in rows:
        if kind == "sevenseg": ok += dig(r["read"]) == dig(r["truth"])
        else:
            try: ok += abs(float(r["read"]) - float(r["truth"])) < 0.0005
            except Exception: pass
    return ok, len(rows)
s7 = scale_score(os.path.join(L, "runs/scale/read_sevenseg_0.8B.csv"), "sevenseg")
scm = scale_score(os.path.join(L, "runs/scale/read_commons_0.8B.csv"), "commons")
jd = os.path.join(L, "runs/judge")
jt = json.load(open(os.path.join(jd, "result_c024_HK_SW____Sheung_Wan_______Queen_s_R.json"), encoding="utf-8"))
jm = json.load(open(os.path.join(jd, "result_c041_Weighing_Machine_In_Market.json"), encoding="utf-8"))
assert jt["payable"] and not jm["payable"], "the run files do not match the story (tomato payable, market held)"
card_t = Image.open(os.path.join(jd, "result_c024_HK_SW____Sheung_Wan_______Queen_s_R.png")).convert("RGB")
card_m = Image.open(os.path.join(jd, "result_c041_Weighing_Machine_In_Market.png")).convert("RGB")
ph_market = Image.open(os.path.join(L, "data/commons/img/c041_Weighing_Machine_In_Market.jpg")).convert("RGB")
ph_shop = Image.open(os.path.join(L, "data/commons/img/c024_HK_SW____Sheung_Wan_______Queen_s_Road_West_shop_____QDAMA_digital_scale_November_2020_SS2.jpg")).convert("RGB")
ph_tom = Image.open(os.path.join(L, "data/veg/Vegetable Images/test/Tomato/1001.jpg")).convert("RGB")

# ---- the look: a real market photo as the table, paper with grain, a highlighter, pen notes, prints with shadows
def cover(im, w, h):
    r = max(w / im.width, h / im.height); im2 = im.resize((int(im.width * r) + 1, int(im.height * r) + 1), Image.LANCZOS)
    x, y = (im2.width - w) // 2, (im2.height - h) // 2; return im2.crop((x, y, x + w, y + h))
def backdrop():
    bg = cover(ph_market, W, H).filter(ImageFilter.GaussianBlur(18)); bg = ImageEnhance.Brightness(bg).enhance(0.5)
    mask = Image.new("L", (W, H), 0); ImageDraw.Draw(mask).ellipse((-W * 0.2, -H * 0.3, W * 1.2, H * 1.3), fill=255)
    mask = mask.filter(ImageFilter.GaussianBlur(140))
    return Image.composite(bg, Image.blend(bg, Image.new("RGB", (W, H), (10, 8, 6)), 0.55), mask)
BG = backdrop()
def paper(w, h, tone=(246, 242, 232), grain=0.07):
    p = Image.new("RGB", (w, h), tone); n = Image.effect_noise((w, h), 22).convert("RGB")
    return Image.blend(p, ImageChops.multiply(n, Image.new("RGB", (w, h), tone)).point(lambda v: min(255, int(v * 1.95))), grain)
def place(base, obj, cx, cy, angle=0.0, blur=11, off=(9, 13), dark=0.5):
    r = obj.convert("RGBA").rotate(angle, resample=Image.BICUBIC, expand=True); m = r.split()[3]
    sm = m.point(lambda v: int(v * dark)).filter(ImageFilter.GaussianBlur(blur))
    x, y = int(round(cx - r.width / 2)), int(round(cy - r.height / 2))
    base.paste((14, 11, 9), (x + off[0], y + off[1], x + off[0] + r.width, y + off[1] + r.height), sm)
    base.paste(r, (x, y), m)
def highlight(d, box, seed=1):
    rnd = random.Random(seed); x0, y0, x1, y1 = box; h = y1 - y0
    d.polygon([(x0 - 7, y0 + h * 0.22 + rnd.uniform(-2, 2)), (x1 + 8, y0 + h * 0.16 + rnd.uniform(-2, 2)),
               (x1 + 5, y1 + 3 + rnd.uniform(-2, 2)), (x0 - 5, y1 + 6 + rnd.uniform(-2, 2))], fill=HIL)
def text_hl(d, xy, txt, f, part=None, seed=1):
    """draw a line of serif text, with a highlighter stroke behind `part` (or the whole line)"""
    x, y = xy
    if part is not None:
        i = txt.find(part) if part else 0
        if i >= 0:
            px0 = x + d.textlength(txt[:i], font=f); px1 = px0 + d.textlength(part or txt, font=f)
            bb = d.textbbox((x, y), txt, font=f); highlight(d, (px0, bb[1], px1, bb[3]), seed)
    d.text((x, y), txt, fill=INK, font=f)
def hand_note(txt, sz, color, angle=-3.0, pad=10):
    f = handf(sz); tmp = ImageDraw.Draw(Image.new("RGBA", (10, 10)))
    bb = tmp.textbbox((0, 0), txt, font=f); w, h = bb[2] - bb[0] + 2 * pad, bb[3] - bb[1] + 2 * pad
    im = Image.new("RGBA", (w, h), (0, 0, 0, 0)); ImageDraw.Draw(im).text((pad - bb[0], pad - bb[1]), txt, fill=color + (255,), font=f)
    return im.rotate(angle, resample=Image.BICUBIC, expand=True)
def put(base, im, x, y):
    base.paste(im, (int(x), int(y)), im)
def polaroid(im, w, label=None, bottom=58, border=14, label_sz=40):
    r = w / im.width; ph = im.resize((w, int(im.height * r)), Image.LANCZOS)
    p = paper(w + 2 * border, ph.height + border + bottom, tone=(251, 250, 246), grain=0.04); p.paste(ph, (border, border))
    if label:
        n = hand_note(label, label_sz, BLUE, angle=-1.5, pad=4).convert("RGBA")
        p.paste(n, (border + 6, ph.height + border + (bottom - n.height) // 2 + 2), n)
    return p
def sticky(txt, w=330, h=150, sz=40, color=BLUE):
    s = paper(w, h, tone=(253, 236, 140), grain=0.05); d = ImageDraw.Draw(s); f = handf(sz)
    words, lines, cur = txt.split(), [], ""
    for wd in words:
        t = (cur + " " + wd).strip()
        if d.textlength(t, font=f) > w - 36 and cur: lines.append(cur); cur = wd
        else: cur = t
    lines.append(cur); y = (h - len(lines) * (sz + 4)) // 2 - 4
    for ln in lines: d.text((18, y), ln, fill=color, font=f); y += sz + 4
    return s
def pen_ellipse(im, box, color=RED, width=4, seed=3):
    d = ImageDraw.Draw(im); rnd = random.Random(seed); x0, y0, x1, y1 = box
    for k in range(2):
        j = [rnd.uniform(-6, 6) for _ in range(4)]
        d.arc((x0 + j[0], y0 + j[1], x1 + j[2], y1 + j[3]), start=200 + 15 * k, end=200 + 15 * k + 335, fill=color, width=width)
def multiply_hl(card, box, seed=2):
    layer = Image.new("RGB", card.size, (255, 255, 255)); highlight(ImageDraw.Draw(layer), box, seed)
    return ImageChops.multiply(card, layer)

# ---- the scenes: each returns its stage images (frames reveal them one by one)
def s_title():
    f = BG.copy()
    disp = ph_market.crop((0, 0, ph_market.width, int(ph_market.height * 0.34)))
    place(f, polaroid(disp, 380, label="an Indian market scale"), 990, 330, angle=4)
    card = paper(640, 340); d = ImageDraw.Draw(card)
    d.text((46, 34), "Tarazu", fill=INK, font=serifb(96))
    d.text((50, 168), "the street vendor's own phone", fill=INK, font=serif(35))
    d.text((50, 214), "as the cashier at the cart", fill=INK, font=serif(35))
    n = hand_note("no new scale, no cable", 44, BLUE, angle=-2); card.paste(n, (44, 262), n)
    place(f, card, 430, 360, angle=-2)
    return [f]
def s_problem():
    f = BG.copy(); sheet = paper(1060, 450); d = ImageDraw.Draw(sheet); g = serif(35)
    text_hl(d, (56, 52), "75.5 lakh street vendors are on PM SVANidhi.", g)
    text_hl(d, (56, 116), "About 20 lakh of them are still not onboarded digitally.", g, part="20 lakh", seed=5)
    text_hl(d, (56, 196), "At the cart the vendor works out weight x rate in the rush,", g)
    text_hl(d, (56, 254), "and the customer types the amount into a static QR.", g)
    n = hand_note("wrong amounts, fake payment screens", 48, RED, angle=-3); sheet.paste(n, (300, 330), n)
    place(f, sheet, 640, 365, angle=1)
    return [f]
def s_inputs():
    f = BG.copy()
    place(f, polaroid(ph_tom, 330, label="the produce"), 430, 410, angle=-4)
    place(f, polaroid(ph_shop, 300, label="the vendor's own scale", label_sz=36), 860, 420, angle=3)
    strip = paper(720, 92); ImageDraw.Draw(strip).text((40, 22), "The phone camera sees both.", fill=INK, font=serif(40))
    place(f, strip, 640, 92, angle=-1)
    return [f]
def s_readings():
    lines = ["%s (%.0f%%), named by the produce model" % (jt["item"], 100 * jt["item_confidence"]),
             "%.3f kg, read off the scale's own display" % jt["scale_read"]["weight"],
             "Rs %g/kg, today's mandi rate (%s)" % (jt["rate"], jt["mandi"]["market"]),
             "Total Rs %.2f" % jt["total"]]
    disp = ph_shop.crop((int(ph_shop.width * 0.30), int(ph_shop.height * 0.02), int(ph_shop.width * 0.75), int(ph_shop.height * 0.18)))
    out = []
    for k in range(len(lines) + 1):
        f = BG.copy()
        place(f, polaroid(disp, 330, label="the scale's own display", label_sz=34), 1082, 260, angle=3)
        sheet = paper(800, 480); d = ImageDraw.Draw(sheet)
        d.text((48, 40), "What Tarazu reads", fill=INK, font=serifb(42))
        y = 128
        for i, ln in enumerate(lines[:k]):
            last = i == len(lines) - 1
            text_hl(d, (52, y), ("%d   " % (i + 1)) + ln, serifb(38) if last else serif(31), part=("Total Rs %.2f" % jt["total"]) if last else None, seed=9)
            y += 70 if not last else 80
        place(f, sheet, 470, 380, angle=-1.2)
        out.append(f)
    return out
def s_result():
    f = BG.copy(); c = card_t.copy()
    c = multiply_hl(c, (628, 262, 912, 314), seed=4)
    place(f, c.resize((1080, int(1080 * c.height / c.width)), Image.LANCZOS), 640, 360, angle=-0.8)
    place(f, sticky("exact amount, the customer types nothing", w=340, h=150, sz=40), 1075, 600, angle=4, blur=7, off=(5, 8))
    return [f]
def s_held():
    f = BG.copy(); c = card_m.copy()
    pen_ellipse(c, (524, 342, 1024, 412))
    place(f, c.resize((1080, int(1080 * c.height / c.width)), Image.LANCZOS), 640, 350, angle=0.8)
    place(f, sticky("a misread never turns into a wrong QR", w=340, h=150, sz=40, color=RED), 1060, 600, angle=-3, blur=7, off=(5, 8))
    return [f]
def s_results():
    lines = ["%s of %s vegetable photos named right" % (format(pr["test_correct"], ","), format(pr["test_n"], ",")),
             "%d of %d real shop displays read exactly" % s7,
             "%d of %d real shop and market scales read exactly" % scm,
             "%.1f s for the whole loop, on a laptop CPU" % jt["seconds_total"]]
    out = []
    for k in range(len(lines) + 1):
        f = BG.copy(); sheet = paper(940, 520); d = ImageDraw.Draw(sheet)
        d.text((52, 40), "Tested on real photos", fill=INK, font=serifb(44))
        y = 128
        for ln in lines[:k]: text_hl(d, (56, y), ln, serif(32)); y += 62
        d.text((56, 404), "github.com/naivedhya27-cmyk/tarazu", fill=INK, font=serifi(30))
        if k == len(lines):
            n = hand_note("next: on the iQOO 16, offline at the cart", 40, BLUE, angle=-2); sheet.paste(n, (270, 446), n)
        place(f, sheet, 640, 368, angle=-0.6)
        out.append(f)
    return out

SCENES = [("title", s_title, 4.5), ("problem", s_problem, 6.5), ("inputs", s_inputs, 5.5), ("readings", s_readings, 8.0),
          ("result", s_result, 7.0), ("held", s_held, 6.5), ("results", s_results, 7.5)]
FADE = int(0.5 * FPS); REVEAL = int(0.35 * FPS)
mp4 = os.path.join(a.out, "demo.mp4")
ff = subprocess.Popen([a.ffmpeg, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", "%dx%d" % (W, H), "-r", str(FPS), "-i", "-",
                       "-c:v", "libx264", "-threads", "8", "-pix_fmt", "yuv420p", "-crf", "21", "-preset", "medium", "-movflags", "+faststart", mp4],
                      stdin=subprocess.PIPE)
prev, total = None, 0
for name, fn, dur in SCENES:
    st = fn(); n = int(dur * FPS); k = len(st)
    if k == 1: starts = [0]
    else: starts = [0] + [int(n * (0.12 + 0.62 * i / (k - 2 if k > 2 else 1))) for i in range(k - 1)]
    for j in range(n):
        idx = max(i for i in range(k) if starts[i] <= j)
        fr = st[idx]
        if idx > 0 and j - starts[idx] < REVEAL: fr = Image.blend(st[idx - 1], st[idx], (j - starts[idx] + 1) / REVEAL)
        if prev is not None and j < FADE: fr = Image.blend(prev, fr, (j + 1) / FADE)
        ff.stdin.write(fr.tobytes()); total += 1
    st[-1].save(os.path.join(a.check, "scene_%s.png" % name))
    if name == "title": st[0].convert("RGB").save(os.path.join(a.out, "poster.jpg"), quality=88)
    prev = st[-1]
ff.stdin.close(); rc = ff.wait()
print("RESULT demo video: %s, %d frames, %.1f s, %d bytes, ffmpeg exit %d" % (mp4, total, total / FPS, os.path.getsize(mp4) if os.path.exists(mp4) else 0, rc))
