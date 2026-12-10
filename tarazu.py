# tarazu.py - Tarazu core loop: the street vendor's own phone as the cashier at the cart.
#  1. camera -> the produce (MobileNetV3-Large backbone + linear head, 4.2 M parameters, on-device class)
#  2. camera -> the vendor's own digital scale: weight, and rate and total when the scale shows them (Qwen3.5-0.8B vision model, local)
#  3. rate: the scale's own rate, else the vendor's rate (--rate; spoken in the app), else today's official mandi modal price as a guide
#     (Agmarknet daily prices, data.gov.in open API)
#  4. total -> exact-amount UPI deep link and QR -> one ledger row per sale (UPI or cash) -> the month's record of digital sales
# Use: python tarazu.py --scale <photo> [--produce <photo>] [--rate <Rs per kg>] [--vpa <vendor UPI ID>] [--name <vendor name>]
#                       [--state Rajasthan] [--market Jaipur] [--out <dir>] [--vlm <model dir or hub id>] [--head <produce_head.npz>]
import sys, os, re, json, time, csv, argparse, datetime, urllib.request, urllib.parse
T0 = time.time()
for _m in ("fla", "causal_conv1d"):          # CPU: keep the pure-PyTorch path (those kernels need CUDA)
    sys.modules[_m] = None
os.environ.setdefault("USE_HUB_KERNELS", "NO")
here = os.path.dirname(os.path.abspath(__file__))
ap = argparse.ArgumentParser()
ap.add_argument("--scale", required=True); ap.add_argument("--produce"); ap.add_argument("--rate", type=float)
ap.add_argument("--vpa", default="VENDOR-UPI-ID"); ap.add_argument("--name", default="Tarazu vendor")
ap.add_argument("--state", default="Rajasthan"); ap.add_argument("--market", default="Jaipur")
ap.add_argument("--out", default=os.path.join(here, "out")); ap.add_argument("--vlm", default="Qwen/Qwen3.5-0.8B")
ap.add_argument("--head", default=os.path.join(here, "models", "produce_head.npz")); ap.add_argument("--threads", type=int, default=8)
ap.add_argument("--pylib", default="")
ap.add_argument("--max-side", type=int, default=768, help="long side of the scale photo sent to the vision model (fewer pixels, faster)")
ap.add_argument("--mandi-cache", default="", help="the day's mandi rates saved once each morning (JSON from the daily fetch)")
a = ap.parse_args()
if a.pylib: sys.path.append(a.pylib)
os.makedirs(a.out, exist_ok=True)
import numpy as np, torch
from PIL import Image, ImageDraw, ImageFont
torch.set_num_threads(a.threads)
steps = {}

# 1. the produce, from its photo
item, item_p = None, None
if a.produce:
    t = time.time()
    import timm
    z = np.load(a.head, allow_pickle=False)
    bb = timm.create_model("mobilenetv3_large_100.ra_in1k", pretrained=True, num_classes=0).eval()
    tf = timm.data.create_transform(**timm.data.resolve_data_config({}, model=bb))
    with torch.inference_mode():
        f = bb(tf(Image.open(a.produce).convert("RGB")).unsqueeze(0)).numpy()[0]
    lg = z["W"] @ f + z["b"]; p = np.exp(lg - lg.max()); p /= p.sum()
    k = int(p.argmax()); item, item_p = str(z["classes"][k]).replace("_", " "), float(p[k])
    steps["produce_s"] = round(time.time() - t, 2)

# 2. the scale display, from its photo
t = time.time()
from transformers import AutoProcessor, AutoModelForImageTextToText
proc = AutoProcessor.from_pretrained(a.vlm)
vlm = AutoModelForImageTextToText.from_pretrained(a.vlm, dtype=torch.float32).eval()
steps["vlm_load_s"] = round(time.time() - t, 2)
def ask(img, prompt, n=48):
    msgs = [{"role": "user", "content": [{"type": "image", "image": img}, {"type": "text", "text": prompt}]}]
    inp = proc.apply_chat_template(msgs, add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="pt", enable_thinking=False)
    with torch.inference_mode():
        g = vlm.generate(**inp, max_new_tokens=n, do_sample=False)
    return proc.batch_decode(g[:, inp["input_ids"].shape[1]:], skip_special_tokens=True)[0].strip()
t = time.time()
simg = Image.open(a.scale).convert("RGB")
if max(simg.size) > a.max_side:
    simg.thumbnail((a.max_side, a.max_side))
# one display at a time: a single-number answer keeps the decimal point (a three-field JSON answer dropped it)
P_W = ("This is a shop weighing scale. Read the WEIGHT on its digital display, in kg. Copy the digits exactly as shown, with the decimal point "
       "where it is shown. Reply with the number only.")
P_R = ("This is a shop weighing scale. If it has a separate display for the RATE (unit price per kg), read that display exactly as shown, "
       "with its decimal point. If it has no rate display, or the display is blank, reply 0. Reply with the number only.")
P_T = ("This is a shop weighing scale. If it has a separate display for the TOTAL PRICE to pay, read that display exactly as shown, "
       "with its decimal point. If it has no total display, or the display is blank, reply 0. Reply with the number only.")
def first_num(s):
    m = re.search(r"-?\d+(?:[.,]\d+)?", s.replace(" ", ""))
    return float(m.group(0).replace(",", ".")) if m else 0.0
raw = {"weight": ask(simg, P_W, 16)}
raw["rate"] = ask(simg, P_R, 16)
rd = {"weight": first_num(raw["weight"]), "rate": first_num(raw["rate"]), "total": 0.0}
if rd["rate"] > 0:                       # a price-computing scale: read its own total too, to check it
    raw["total"] = ask(simg, P_T, 16); rd["total"] = first_num(raw["total"])
steps["scale_read_s"] = round(time.time() - t, 2)

# 3. the rate, and today's official mandi price as a guide
AGM = {"Bean": "Beans", "Bitter Gourd": "Bitter gourd", "Bottle Gourd": "Bottle gourd", "Brinjal": "Brinjal", "Cabbage": "Cabbage",
       "Capsicum": "Capsicum", "Carrot": "Carrot", "Cauliflower": "Cauliflower", "Cucumber": "Cucumbar(Kheera)", "Papaya": "Papaya",
       "Potato": "Potato", "Pumpkin": "Pumpkin", "Radish": "Raddish", "Tomato": "Tomato"}
mandi = None
if item and a.mandi_cache and os.path.exists(a.mandi_cache):       # the day's rates, fetched once each morning, read offline at every sale
    c = json.load(open(a.mandi_cache, encoding="utf-8")).get("items", {})
    if item in c: mandi = dict(c[item]); mandi["from_cache"] = os.path.basename(a.mandi_cache)
if mandi is None and item and item in AGM:
    t = time.time()
    q = {"api-key": "579b464db66ec23bdd000001cdd3946e44ce4aad7209ff7b23ac571b", "format": "json", "limit": "10",
         "filters[state.keyword]": a.state, "filters[commodity]": AGM[item]}
    try:
        rq = urllib.request.Request("https://api.data.gov.in/resource/9ef84268-d588-465a-a308-a864a43d0070?" + urllib.parse.urlencode(q),
                                    headers={"User-Agent": "Mozilla/5.0 (Tarazu core loop)"})
        with urllib.request.urlopen(rq, timeout=40) as r:
            recs = json.load(r).get("records", [])
        if recs:
            pick = [x for x in recs if a.market.lower() in (x.get("district", "") + " " + x.get("market", "")).lower()] or recs
            x = pick[0]
            mandi = dict(market=x["market"], district=x["district"], date=x["arrival_date"], modal_rs_per_quintal=float(x["modal_price"]),
                         modal_rs_per_kg=round(float(x["modal_price"]) / 100, 2), source="Agmarknet daily prices, data.gov.in resource 9ef84268")
    except Exception as e:
        mandi = dict(error=type(e).__name__)
    steps["mandi_s"] = round(time.time() - t, 2)
if rd["rate"] > 0: rate, rate_from = rd["rate"], "the scale's own rate display"
elif a.rate: rate, rate_from = a.rate, "the vendor's rate"
elif mandi and "modal_rs_per_kg" in mandi: rate, rate_from = mandi["modal_rs_per_kg"], "today's mandi modal price (guide; the vendor sets the selling rate)"
else: rate, rate_from = 0.0, "none"

# 4. total, check, UPI link and QR, ledger row
w = rd["weight"]
calc = round(rate * w + 1e-9, 2)
payable = True
if rd["total"] > 0 and rate > 0 and w > 0:
    agree = abs(calc - rd["total"]) <= max(0.02, 0.005 * rd["total"])
    total = rd["total"] if agree else calc
    check = "scale total %.2f %s rate x weight %.2f" % (rd["total"], "matches" if agree else "differs from", calc)
    if not agree:      # never show a payable QR on a reading the scale's own arithmetic contradicts: the vendor confirms first
        payable = False
        check += "; displays disagree, the vendor confirms the total before any QR"
else:
    total, check = calc, "total = rate x weight"
if total <= 0:
    payable = False
note = "Tarazu %s %.3f kg" % (item or "sale", w)
link = "upi://pay?" + urllib.parse.urlencode({"pa": a.vpa, "pn": a.name, "am": "%.2f" % total, "cu": "INR", "tn": note}, quote_via=urllib.parse.quote)
import qrcode
qr = qrcode.make(link).convert("RGB")
stamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
led = os.path.join(a.out, "ledger.csv"); new = not os.path.exists(led)
with open(led, "a", newline="", encoding="utf-8") as fh:
    wr = csv.writer(fh)
    if new: wr.writerow(["time", "item", "weight_kg", "rate_rs_per_kg", "total_rs", "mode", "scale_photo", "produce_photo"])
    wr.writerow([stamp, item or "", "%.3f" % w, "%.2f" % rate, "%.2f" % total, "UPI QR shown" if payable else "held: the vendor confirms the total",
                 os.path.basename(a.scale), os.path.basename(a.produce or "")])
if payable:
    speak = "Kul %s rupaye%s" % (("%.2f" % total).replace(".00", ""), (", %s %.3f kilo" % (item, w)) if item else "")
else:      # never speak a total the scale's own displays contradict
    speak = "Total check kijiye"

# result card: the inputs, the readings, the QR
W_, H_ = 1400, 760
card = Image.new("RGB", (W_, H_), "white"); d = ImageDraw.Draw(card)
def font(sz):
    for f_ in ("C:/Windows/Fonts/arial.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"):
        if os.path.exists(f_): return ImageFont.truetype(f_, sz)
    return ImageFont.load_default()
x = 30
for ph in [a.scale] + ([a.produce] if a.produce else []):
    im = Image.open(ph).convert("RGB"); im.thumbnail((330, 700)); card.paste(im, (x, 30)); x += im.width + 20
y = 40; x0 = max(x + 10, 560)
lines = [("Tarazu", 44)]
if item: lines.append(("Item: %s (%.1f%%)" % (item, 100 * item_p), 30))
lines += [("Weight: %.3f kg" % w, 30), ("Rate: Rs %.2f / kg" % rate, 30), ("  from %s" % rate_from, 20),
          ("Total: Rs %.2f%s" % (total, "" if payable else " (not confirmed)"), 40)]
lines += [(part, 20) for part in check.split("; ")]
if mandi and "modal_rs_per_kg" in mandi:
    lines.append(("Mandi guide %s: Rs %.2f/kg (%s, %s)" % (mandi["market"], mandi["modal_rs_per_kg"], mandi["date"], "Agmarknet"), 20))
for s, sz in lines:
    d.text((x0, y), s, fill="black", font=font(sz)); y += sz + 14
if payable:
    qr2 = qr.resize((300, 300)); card.paste(qr2, (x0, y + 6))
    d.text((x0 + 320, y + 20), "Exact-amount UPI QR", fill="black", font=font(22))
    d.text((x0 + 320, y + 52), "Rs %.2f, no typing" % total, fill="black", font=font(22))
else:
    d.text((x0, y + 20), "No QR: the vendor confirms the total first", fill="black", font=font(24))
d.text((x0 + 320, y + 84), "Speaks: \"%s\"" % speak, fill="black", font=font(18))
elapsed = round(time.time() - T0, 1)
d.text((x0 + 320, y + 116), "%.1f s on a laptop CPU" % elapsed, fill="black", font=font(18))
base = os.path.splitext(os.path.basename(a.scale))[0][:40]
card.save(os.path.join(a.out, "result_%s.png" % base))
if payable: qr.save(os.path.join(a.out, "upi_qr_%s.png" % base))
res = dict(time=stamp, scale_photo=os.path.basename(a.scale), produce_photo=os.path.basename(a.produce) if a.produce else None, item=item,
           item_confidence=item_p, scale_raw=raw, scale_read=rd, rate=rate, rate_from=rate_from, total=total, check=check, payable=payable,
           mandi=mandi, upi_link=link if payable else None, speak=speak, steps=steps, seconds_total=elapsed)
json.dump(res, open(os.path.join(a.out, "result_%s.json" % base), "w"), indent=1)
print(json.dumps(res, indent=1))
print("RESULT Tarazu: %s%.3f kg x Rs %.2f/kg = Rs %.2f (%s); %s; %.1f s in all" % ((item + ", ") if item else "", w, rate, total, check,
      "UPI QR made" if payable else "no QR: the vendor confirms the total first", elapsed))
