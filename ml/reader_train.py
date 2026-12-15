# reader_train.py - Tarazu on the phone, step 2: a small seven-segment digit reader for the scale display, trained on real shop
# displays: Kaggle loclaurote/seven-segment-display-dataset-yolov5 (CC0; shelf price displays, Intermarche Retail France; a Roboflow
# export at 416x416, stretched, with three augmented copies of each train photo and none of valid or test).
# Checked on the same 204 untouched test and valid displays the Round 1 vision model (Qwen3.5-0.8B) read: 145 of 204 exact, 2.7 s a photo.
# Fixed before any look at those 204 photos: YOLO11n from its COCO weights; input 320x320; 2.5 hours of training on the 4-vCPU runner
# (Ultralytics turns the time into epochs after the first one); no left-right flips (a mirrored 2 is not a 2); no model picked on
# valid or test (the last weights); class '66' (the dataset's second glyph for 6) read as 6.
# A read: the digit boxes of the largest number (height at least 60% of the tallest box, the rule that made the truth), left to right.
# Its confidence is the lowest box score in it. Unsure reads are rejected and the app waits for the next frame (Laroca et al. 2021).
# The app's cut-off is set on the valid photos only (it rejects 10% of them) and then scored on the test photos only.
# Use: python ml/reader_train.py <unzipped dataset folder> <out_dir> [--smoke]
import sys, os, json, time, csv, glob, math, hashlib, shutil
import numpy as np, yaml
from PIL import Image

src, out = sys.argv[1], sys.argv[2]
smoke = "--smoke" in sys.argv
os.makedirs(out, exist_ok=True)
IMGSZ, HOURS, BATCH, SEED, THREADS = 320, 2.5, 16, 0, 4
CONF, IOU, BIG = 0.25, 0.5, 0.6

found = sorted(glob.glob(os.path.join(src, "**", "data.yaml"), recursive=True))
if not found:
    sys.exit("no data.yaml under " + src)
root = os.path.dirname(found[0])
with open(found[0], encoding="utf-8") as fh:
    names = [str(n) for n in yaml.safe_load(fh)["names"]]
data = os.path.join(out, "sevenseg.yaml")
with open(data, "w", encoding="utf-8") as fh:
    yaml.safe_dump(dict(path=root, train="train/images", val="valid/images", test="test/images", nc=len(names), names=names), fh)


def digits_of(rows):
    mh = max(r[4] for r in rows)
    big = sorted([r for r in rows if r[4] >= BIG * mh], key=lambda r: r[1])
    return [names[int(r[0])] for r in big]


ev = []
for split in ("test", "valid"):
    for lf in sorted(glob.glob(os.path.join(root, split, "labels", "*.txt"))):
        with open(lf, encoding="utf-8") as fh:
            rows = [[float(v) for v in l.split()[:5]] for l in fh.read().splitlines() if l.strip()]
        if not rows:
            continue
        dg = digits_of(rows)
        img = os.path.join(root, split, "images", os.path.basename(lf)[:-4] + ".jpg")
        if "66" in dg or not os.path.exists(img):
            continue
        ev.append(dict(file=os.path.basename(img), split=split, path=img, truth="".join(dg)))
print("eval displays: %d (%d test, %d valid)" % (len(ev), sum(e["split"] == "test" for e in ev), sum(e["split"] == "valid" for e in ev)), flush=True)


def dhash(p):
    a = np.asarray(Image.open(p).convert("L").resize((9, 8), Image.BILINEAR), dtype=np.int16)
    return (a[:, 1:] > a[:, :-1]).flatten()


trn = sorted(glob.glob(os.path.join(root, "train", "images", "*.jpg")))
H = np.array([dhash(p) for p in trn])
for e in ev:
    e["near_train_bits"] = int((H != dhash(e["path"])).sum(1).min())
    with open(e["path"], "rb") as fh:
        e["md5"] = hashlib.md5(fh.read()).hexdigest()
if smoke:
    ev = ev[:10]

import torch  # noqa: E402
import ultralytics  # noqa: E402
from ultralytics import YOLO  # noqa: E402

torch.set_num_threads(THREADS)
t0 = time.time()
kw = dict(data=data, imgsz=IMGSZ, batch=BATCH, device="cpu", workers=2, seed=SEED, deterministic=True, fliplr=0.0,
          val=False, plots=False, project=out, name="train", exist_ok=True, cache="ram", verbose=False)
kw.update(dict(epochs=1, fraction=0.05) if smoke else dict(epochs=300, time=HOURS))
YOLO("yolo11n.pt").train(**kw)
train_min = (time.time() - t0) / 60
last = os.path.join(out, "train", "weights", "last.pt")
with open(os.path.join(out, "train", "results.csv"), encoding="utf-8") as fh:
    epochs_run = max(0, len(fh.read().strip().splitlines()) - 1)
print("trained %d epochs in %.0f min" % (epochs_run, train_min), flush=True)

model = YOLO(last)
reader = os.path.join(out, "sevenseg_reader.onnx")
shutil.copy(model.export(format="onnx", imgsz=IMGSZ, opset=17, simplify=True, dynamic=False, batch=1, device="cpu"), reader)
with open(os.path.join(out, "sevenseg_labels.txt"), "w", encoding="utf-8", newline="\n") as fh:
    fh.write("\n".join(names) + "\n")
mp = {}
for split in ("val", "test"):
    m = model.val(data=data, imgsz=IMGSZ, split=split, batch=16, device="cpu", plots=False, verbose=False, project=out, name="val_" + split, exist_ok=True)
    mp["map50_" + split], mp["map50_95_" + split] = round(float(m.box.map50), 4), round(float(m.box.map), 4)

import onnxruntime as ort  # noqa: E402


def session(th):
    so = ort.SessionOptions()
    so.intra_op_num_threads = th
    so.inter_op_num_threads = 1
    return ort.InferenceSession(reader, so, providers=["CPUExecutionProvider"])


sess = session(THREADS)
iname, oshape = sess.get_inputs()[0].name, sess.get_outputs()[0].shape


def prep(p):
    im = Image.open(p).convert("RGB").resize((IMGSZ, IMGSZ), Image.BILINEAR)
    return (np.asarray(im, dtype=np.float32) / 255.0).transpose(2, 0, 1)[None].copy()


def decode(y):
    y = y[0]  # [4 + classes, anchors]: centre x, centre y, width, height in input pixels, then one score per class
    sc_all = y[4:]
    cls, sc = sc_all.argmax(0), sc_all.max(0)
    k = np.where(sc >= CONF)[0]
    if not len(k):
        return []
    k = k[np.argsort(-sc[k])]
    cx, cy, w, h = y[0, k], y[1, k], y[2, k], y[3, k]
    x1, y1, x2, y2 = cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2
    area, alive, keep = w * h, np.ones(len(k), bool), []
    for i in range(len(k)):
        if not alive[i]:
            continue
        keep.append(i)
        iw = np.clip(np.minimum(x2[i], x2) - np.maximum(x1[i], x1), 0, None)
        ih = np.clip(np.minimum(y2[i], y2) - np.maximum(y1[i], y1), 0, None)
        alive &= (iw * ih) / (area[i] + area - iw * ih + 1e-9) < IOU
        if len(keep) >= 60:
            break
    return [(int(cls[k[i]]), float(sc[k[i]]), float(cx[i]), float(cy[i]), float(w[i]), float(h[i])) for i in keep]


def read(dets):
    if not dets:
        return "", 0.0, 0
    mh = max(d[5] for d in dets)
    big = sorted([d for d in dets if d[5] >= BIG * mh], key=lambda d: d[2])
    return "".join("6" if names[d[0]] == "66" else names[d[0]] for d in big), min(d[1] for d in big), len(big)


for e in ev:
    t1 = time.perf_counter()
    s, c, nb = read(decode(sess.run(None, {iname: prep(e["path"])})[0]))
    e.update(read=s, conf=round(c, 4), boxes=nb, ok=bool(s == e["truth"]), ms=round((time.perf_counter() - t1) * 1000, 1))


def wilson(k, n, z=1.959964):
    if not n:
        return [None, None]
    p = k / n
    den = 1 + z * z / n
    cen, half = (p + z * z / (2 * n)) / den, z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return [round(100 * (cen - half), 1), round(100 * (cen + half), 1)]


n, k = len(ev), sum(e["ok"] for e in ev)
by = sorted(ev, key=lambda e: e["conf"])
curve = []
for frac in (0.0, 0.05, 0.10, 0.15, 0.20):
    r = int(math.ceil(frac * n))
    acc = by[r:]
    kk = sum(e["ok"] for e in acc)
    curve.append(dict(reject_pct=int(round(frac * 100)), rejected=r, accepted=len(acc), exact=kk,
                      exact_pct=round(100 * kk / max(1, len(acc)), 2), wrong_accepted=len(acc) - kk))
vc = sorted(e["conf"] for e in ev if e["split"] == "valid")
tau = vc[int(math.floor(0.10 * len(vc)))] if vc else 0.0
tst = [e for e in ev if e["split"] == "test"]
acc_t = [e for e in tst if e["conf"] >= tau]
far = [e for e in ev if e["near_train_bits"] > 10]
x = prep(ev[0]["path"])
lat = {}
for th in sorted({1, THREADS}):
    s1 = session(th)
    for _ in range(5):
        s1.run(None, {iname: x})
    ts = []
    for _ in range(50):
        t1 = time.perf_counter()
        s1.run(None, {iname: x})
        ts.append((time.perf_counter() - t1) * 1000)
    lat["ms_median50_threads_%d" % th] = round(float(np.median(ts)), 2)

res = dict(model="YOLO11n, COCO weights, fine-tuned with Ultralytics %s" % ultralytics.__version__, smoke=smoke, imgsz=IMGSZ,
           train_hours_budget=None if smoke else HOURS, epochs_run=epochs_run, train_minutes=round(train_min, 1), seed=SEED,
           onnx=os.path.basename(reader), onnx_mb=round(os.path.getsize(reader) / 1e6, 2), opset=17,
           input="%s float32 [1,3,%d,%d] RGB 0..1 (the display crop, stretched)" % (iname, IMGSZ, IMGSZ), output="float32 %s" % oshape,
           classes=names, conf_min=CONF, nms_iou=IOU, largest_number_rule=BIG, eval_n=n,
           eval_test=sum(e["split"] == "test" for e in ev), eval_valid=sum(e["split"] == "valid" for e in ev),
           exact=k, exact_pct=round(100 * k / max(1, n), 2), exact_ci95=wilson(k, n),
           baseline="Qwen3.5-0.8B on the same 204: 145 exact (71.1%), 2.7 s a photo on a laptop CPU",
           rejection_curve=curve, app_cutoff_from_valid=round(tau, 4), test_n=len(tst), test_accepted=len(acc_t),
           test_exact_accepted=sum(e["ok"] for e in acc_t), test_wrong_accepted=sum(not e["ok"] for e in acc_t),
           no_near_copy_in_train_n=len(far), no_near_copy_in_train_exact=sum(e["ok"] for e in far),
           ort_version=ort.__version__, torch_version=torch.__version__, **mp, **lat)
with open(os.path.join(out, "reader_results.json"), "w", encoding="utf-8") as fh:
    json.dump(res, fh, indent=1)
with open(os.path.join(out, "reader_reads.csv"), "w", newline="", encoding="utf-8") as fh:
    w = csv.writer(fh)
    w.writerow(["file", "split", "truth", "read", "conf", "boxes", "ok", "ms", "near_train_bits", "md5"])
    for e in ev:
        w.writerow([e["file"], e["split"], e["truth"], e["read"], e["conf"], e["boxes"], int(e["ok"]), e["ms"], e["near_train_bits"], e["md5"]])
print("RESULT scale reader%s: %d epochs in %.0f min; %d of %d displays read exactly (%.1f%%, 95%% CI %s-%s); at 5%% rejected %.1f%%, "
      "at 15%% rejected %.1f%%; test photos past the valid cut-off: %d of %d, %d exact; mAP50 valid %.3f test %.3f; %.1f MB; %s"
      % (" (smoke)" if smoke else "", epochs_run, train_min, k, n, 100 * k / max(1, n), res["exact_ci95"][0], res["exact_ci95"][1],
         curve[1]["exact_pct"], curve[3]["exact_pct"], len(acc_t), len(tst), res["test_exact_accepted"], mp["map50_val"], mp["map50_test"],
         res["onnx_mb"], ", ".join("%s %.1f ms" % (kk.replace("ms_median50_", ""), v) for kk, v in lat.items())), flush=True)
