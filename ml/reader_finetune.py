# reader_finetune.py - Tarazu's scale reader, fine-tuned on training pictures made the way the Android app makes its own (FixRes:
# Touvron et al., NeurIPS 2019, arXiv 1906.06423: when training and test pictures are made differently, the objects' apparent size
# differs between them, and a short fine-tune in the test-time pre-processing closes the gap).
# The app (ScaleReader.kt) reads only the box the vendor draws over the scale's display: that crop, its shape kept, fitted into 0.65
# of the 320 x 320 input, grey (114) round it. The reader of run 49551867277 (ml/reader_train.py) learned from whole photos stretched
# to 320, with mosaic and a scale gain of 0.5 to 1.5, so in the app's geometry it meets digits at places and sizes it rarely saw.
# Fixed before the run, from the training split alone:
#  - start: last.pt of reader run 49551867277 (YOLO11n, 91 epochs);
#  - pictures: on each train photo with digits, the union of its digit boxes stands for the vendor's box; each side is widened by its
#    own draw from 0.10 to 0.25 of the box's width or height (seed 0), then cut, fitted into 0.65 of the 320 board, grey round it;
#    two such boards per photo; valid and test are never trained on;
#  - training: 1 hour on the 4-vCPU runner (Ultralytics turns the time into epochs after the first), AdamW at 0.0003 (the first run's
#    automatic choice was AdamW at 0.000667) with beta1 0.9, 1 warm-up epoch with the bias rate rising from 0 (Ultralytics' trainer
#    starts it at 0.1 unless the optimizer is 'auto'), no mosaic, scale gain 0.2, translate 0.05, colour jitter as before, no flips;
#    the last weights, nothing picked on valid or test.
# Scored on the same 204 held-out displays: the CI's stretched geometry (the decode check) and the app's own (the box widened by 0.10
# and by 0.25 on each side, fitted into 0.65), on the dataset's labels; both readers are then scored on the audited labels
# (results/reader_miss_audit.csv). Ship rule, fixed before the run: the new reader replaces the app's only if, on the 135 valid
# displays in the app's geometry (audited labels), it reads more of them exactly than the current reader's 130 + 131, neither margin
# lower, with no more wrong reads past its own valid cut-off (current: 2 and 1). The 69 test displays are reported only.
# Use: python ml/reader_finetune.py <unzipped dataset folder> <start last.pt> <out_dir> [--smoke]
import sys, os, json, time, csv, glob, math, hashlib, shutil, random
import numpy as np, yaml
from PIL import Image

IMGSZ, HOURS, BATCH, SEED, THREADS = 320, 1.0, 16, 0, 4
CONF, IOU, BIG = 0.25, 0.5, 0.6
FIT, M_LO, M_HI, PER_PHOTO, GREY = 0.65, 0.10, 0.25, 2, (114, 114, 114)
EVAL_MARGINS = (0.10, 0.25)
LR0, BETA1, WARM, SCALE, TRANSLATE = 0.0003, 0.9, 1.0, 0.2, 0.05
START_RUN = "49551867277"


def rows_of(lf):
    """A YOLO label file's rows: class, centre x, centre y, width, height (0..1 of the photo)."""
    if not os.path.exists(lf):
        return []
    with open(lf, encoding="utf-8") as fh:
        return [[float(v) for v in l.split()[:5]] for l in fh.read().splitlines() if l.strip()]


def digits_of(rows, names):
    """The truth rule of ml/reader_train.py: the boxes of the largest number (height at least 60% of the tallest), left to right."""
    mh = max(r[4] for r in rows)
    return [names[int(r[0])] for r in sorted([r for r in rows if r[4] >= BIG * mh], key=lambda r: r[1])]


def board(im, rows, ml, mr, mt, mb, fit=FIT):
    """The app's picture (ScaleReader.kt): the union of the digit boxes, widened on the left, right, top and bottom by those shares of
    its size, cut, fitted into fit of the board, grey round it. With one margin on all sides it is py/reader_app_check.py's board.
    Returns the board, its labels (class, cx, cy, w, h in 0..1 of the board) and the picture's place on the board."""
    W, H = im.size
    x1 = min(r[1] - r[3] / 2 for r in rows) * W; x2 = max(r[1] + r[3] / 2 for r in rows) * W
    y1 = min(r[2] - r[4] / 2 for r in rows) * H; y2 = max(r[2] + r[4] / 2 for r in rows) * H
    bw, bh = x2 - x1, y2 - y1
    x1, x2 = max(0, x1 - ml * bw), min(W, x2 + mr * bw)
    y1, y2 = max(0, y1 - mt * bh), min(H, y2 + mb * bh)
    c = (int(x1), int(y1), max(int(x1) + 2, int(round(x2))), max(int(y1) + 2, int(round(y2))))
    crop = im.crop(c)
    s = min(IMGSZ * fit / crop.width, IMGSZ * fit / crop.height)
    w, h = max(1, round(crop.width * s)), max(1, round(crop.height * s))
    ox, oy = (IMGSZ - w) // 2, (IMGSZ - h) // 2
    b = Image.new("RGB", (IMGSZ, IMGSZ), GREY)
    b.paste(crop.resize((w, h), Image.BILINEAR), (ox, oy))
    sx, sy = w / crop.width, h / crop.height
    lab = []
    for r in rows:
        a1, a2 = max((r[1] - r[3] / 2) * W, c[0]), min((r[1] + r[3] / 2) * W, c[2])
        b1, b2 = max((r[2] - r[4] / 2) * H, c[1]), min((r[2] + r[4] / 2) * H, c[3])
        if a2 - a1 < 1 or b2 - b1 < 1:
            continue
        X1, X2 = [min(max(ox + (v - c[0]) * sx, 0.0), float(IMGSZ)) for v in (a1, a2)]
        Y1, Y2 = [min(max(oy + (v - c[1]) * sy, 0.0), float(IMGSZ)) for v in (b1, b2)]
        lab.append((int(r[0]), (X1 + X2) / 2 / IMGSZ, (Y1 + Y2) / 2 / IMGSZ, (X2 - X1) / IMGSZ, (Y2 - Y1) / IMGSZ))
    return b, lab, (ox, oy, ox + w, oy + h)


def train_boards(root, smoke=False):
    """The training boards in a fixed order, two per train photo with digits: (name, board, labels, the photo's rows); a photo with
    no digits gives (name, None, None, None) and draws nothing from the generator, so the margins depend on the photo list alone."""
    rng = random.Random(SEED)
    photos = sorted(glob.glob(os.path.join(root, "train", "images", "*.jpg")))
    if smoke:
        photos = photos[:60]
    for p in photos:
        stem = os.path.basename(p)[:-4]
        rows = rows_of(os.path.join(root, "train", "labels", stem + ".txt"))
        if not rows:
            yield stem, None, None, None
            continue
        im = Image.open(p).convert("RGB")
        for k in range(PER_PHOTO):
            ml, mr, mt, mb = [rng.uniform(M_LO, M_HI) for _ in range(4)]
            b, lab, _ = board(im, rows, ml, mr, mt, mb)
            yield "%s_b%d" % (stem, k), b, lab, rows


def big_height(lab):
    """The largest number's median digit height, as a share of the board."""
    mh = max(l[4] for l in lab)
    return float(np.median([l[4] for l in lab if l[4] >= BIG * mh]))


def write_board(d, stem, b, lab):
    b.save(os.path.join(d, "images", stem + ".png"))
    with open(os.path.join(d, "labels", stem + ".txt"), "w", encoding="utf-8", newline="\n") as fh:
        fh.write("".join("%d %.6f %.6f %.6f %.6f\n" % l for l in lab))


def tensor(im):
    return (np.asarray(im, dtype=np.float32) / 255.0).transpose(2, 0, 1)[None].copy()


def decode(y, names):
    """ScaleReader.decode: best class per anchor, score >= 0.25, greedy NMS at IoU 0.5, at most 60 boxes; the largest number's digits
    left to right; its confidence the lowest digit score in it."""
    y = y[0]
    sc_all = y[4:]
    cls, sc = sc_all.argmax(0), sc_all.max(0)
    k = np.where(sc >= CONF)[0]
    if not len(k):
        return "", 0.0, 0
    k = k[np.argsort(-sc[k], kind="stable")]
    cx, cy, w, h = y[0, k], y[1, k], y[2, k], y[3, k]
    keep = []
    for i in range(len(k)):
        if len(keep) >= 60:
            break
        ok = True
        for j in keep:
            iw = min(cx[i] + w[i] / 2, cx[j] + w[j] / 2) - max(cx[i] - w[i] / 2, cx[j] - w[j] / 2)
            ih = min(cy[i] + h[i] / 2, cy[j] + h[j] / 2) - max(cy[i] - h[i] / 2, cy[j] - h[j] / 2)
            if iw > 0 and ih > 0 and iw * ih / (w[i] * h[i] + w[j] * h[j] - iw * ih) >= IOU:
                ok = False
                break
        if ok:
            keep.append(i)
    mh = max(h[i] for i in keep)
    big = sorted([i for i in keep if h[i] >= BIG * mh], key=lambda i: cx[i])
    s = "".join("6" if names[int(cls[k[i]])] == "66" else names[int(cls[k[i]])] for i in big)
    return s, float(min(sc[k[i]] for i in big)), len(big)


def dhash(p):
    a = np.asarray(Image.open(p).convert("L").resize((9, 8), Image.BILINEAR), dtype=np.int16)
    return (a[:, 1:] > a[:, :-1]).flatten()


def wilson(k, n, z=1.959964):
    if not n:
        return [None, None]
    p = k / n
    den = 1 + z * z / n
    cen, half = (p + z * z / (2 * n)) / den, z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return [round(100 * (cen - half), 1), round(100 * (cen + half), 1)]


def q3(v):
    return [round(float(np.percentile(v, p)), 3) for p in (25, 50, 75)] if len(v) else [None, None, None]


def main():
    src, start, out = sys.argv[1], sys.argv[2], sys.argv[3]
    smoke = "--smoke" in sys.argv
    os.makedirs(out, exist_ok=True)
    found = sorted(glob.glob(os.path.join(src, "**", "data.yaml"), recursive=True))
    if not found:
        sys.exit("no data.yaml under " + src)
    root = os.path.dirname(found[0])
    with open(found[0], encoding="utf-8") as fh:
        names = [str(n) for n in yaml.safe_load(fh)["names"]]
    with open(start, "rb") as fh:
        start_sha = hashlib.sha256(fh.read()).hexdigest()

    # the boards: train (two per photo, its own margins each), valid and test (margin 0.10 all round; for model.val's mAP only)
    bd = os.path.join(out, "boards")
    for s in ("train", "valid", "test"):
        for sub in ("images", "labels"):
            os.makedirs(os.path.join(bd, s, sub), exist_ok=True)
    t0 = time.time()
    n_board = n_empty = 0
    h_train = []
    for stem, b, lab, rows in train_boards(root, smoke):
        if b is None:
            n_empty += 1
            continue
        write_board(os.path.join(bd, "train"), stem, b, lab)
        n_board += 1
        h_train.append(big_height(lab))
    for s in ("valid", "test"):
        for p in sorted(glob.glob(os.path.join(root, s, "images", "*.jpg"))):
            stem = os.path.basename(p)[:-4]
            rows = rows_of(os.path.join(root, s, "labels", stem + ".txt"))
            if rows:
                b, lab, _ = board(Image.open(p).convert("RGB"), rows, 0.10, 0.10, 0.10, 0.10)
                write_board(os.path.join(bd, s), stem, b, lab)
    data = os.path.join(out, "sevenseg_app.yaml")
    with open(data, "w", encoding="utf-8") as fh:
        yaml.safe_dump(dict(path=bd, train="train/images", val="valid/images", test="test/images", nc=len(names), names=names), fh)
    ht = q3(h_train)
    print("boards: %d from %d train photos (%d without digits left out) in %.0f s; the largest number's digit height on the board: "
          "median %s (IQR %s-%s)" % (n_board, n_board // PER_PHOTO, n_empty, time.time() - t0, ht[1], ht[0], ht[2]), flush=True)

    # the 204 held-out displays: the same list and truth as ml/reader_train.py
    ev = []
    for s in ("test", "valid"):
        for lf in sorted(glob.glob(os.path.join(root, s, "labels", "*.txt"))):
            rows = rows_of(lf)
            if not rows:
                continue
            dg = digits_of(rows, names)
            img = os.path.join(root, s, "images", os.path.basename(lf)[:-4] + ".jpg")
            if "66" in dg or not os.path.exists(img):
                continue
            ev.append(dict(file=os.path.basename(img), split=s, path=img, truth="".join(dg), rows=rows))
    trn = sorted(glob.glob(os.path.join(root, "train", "images", "*.jpg")))
    H = np.array([dhash(p) for p in trn])
    for e in ev:
        e["near_train_bits"] = int((H != dhash(e["path"])).sum(1).min())
        with open(e["path"], "rb") as fh:
            e["md5"] = hashlib.md5(fh.read()).hexdigest()
    if smoke:
        ev = ev[:10]
    print("eval displays: %d (%d test, %d valid)" % (len(ev), sum(e["split"] == "test" for e in ev), sum(e["split"] == "valid" for e in ev)), flush=True)

    import torch  # noqa: E402
    import ultralytics  # noqa: E402
    from ultralytics import YOLO  # noqa: E402

    torch.set_num_threads(THREADS)
    t1 = time.time()
    kw = dict(data=data, imgsz=IMGSZ, batch=BATCH, device="cpu", workers=2, seed=SEED, deterministic=True,
              optimizer="AdamW", lr0=LR0, lrf=0.01, momentum=BETA1, warmup_epochs=WARM, warmup_bias_lr=0.0,
              mosaic=0.0, close_mosaic=0, mixup=0.0, scale=SCALE, translate=TRANSLATE, degrees=0.0, fliplr=0.0, flipud=0.0,
              val=False, plots=False, project=out, name="train", exist_ok=True, cache="ram", verbose=False)
    kw.update(dict(epochs=1) if smoke else dict(epochs=300, time=HOURS))
    YOLO(start).train(**kw)
    train_min = (time.time() - t1) / 60
    last = os.path.join(out, "train", "weights", "last.pt")
    with open(os.path.join(out, "train", "results.csv"), encoding="utf-8") as fh:
        epochs_run = max(0, len(fh.read().strip().splitlines()) - 1)
    print("fine-tuned %d epochs in %.0f min" % (epochs_run, train_min), flush=True)

    model = YOLO(last)
    reader = os.path.join(out, "sevenseg_reader.onnx")
    shutil.copy(model.export(format="onnx", imgsz=IMGSZ, opset=17, simplify=True, dynamic=False, batch=1, device="cpu"), reader)
    with open(os.path.join(out, "sevenseg_labels.txt"), "w", encoding="utf-8", newline="\n") as fh:
        fh.write("\n".join(names) + "\n")
    mp = {}
    for s in ("val", "test"):
        m = model.val(data=data, imgsz=IMGSZ, split=s, batch=16, device="cpu", plots=False, verbose=False, project=out, name="val_" + s, exist_ok=True)
        mp["map50_box010_" + s], mp["map50_95_box010_" + s] = round(float(m.box.map50), 4), round(float(m.box.map), 4)

    import onnxruntime as ort  # noqa: E402

    def session(th):
        so = ort.SessionOptions()
        so.intra_op_num_threads = th
        so.inter_op_num_threads = 1
        return ort.InferenceSession(reader, so, providers=["CPUExecutionProvider"])

    sess = session(THREADS)
    iname, oshape = sess.get_inputs()[0].name, sess.get_outputs()[0].shape
    geoms = ["stretched"] + ["box_%.2f_fit%.2f" % (m, FIT) for m in EVAL_MARGINS]
    app_rows, h_eval = [], {g: [] for g in geoms[1:]}
    for e in ev:
        im = Image.open(e["path"]).convert("RGB")
        for g in geoms:
            if g == "stretched":
                x = tensor(im.resize((IMGSZ, IMGSZ), Image.BILINEAR))
            else:
                m = float(g.split("_")[1])
                b, lab, _ = board(im, e["rows"], m, m, m, m)
                x = tensor(b)
                h_eval[g].append(big_height(lab))
            t2 = time.perf_counter()
            s, c, nb = decode(sess.run(None, {iname: x})[0], names)
            ms = round((time.perf_counter() - t2) * 1000, 1)
            app_rows.append(dict(file=e["file"], split=e["split"], geometry=g, truth=e["truth"], read=s, conf=round(c, 4), boxes=nb,
                                 ok=int(s == e["truth"]), ms=ms))
            if g == "stretched":
                e.update(read=s, conf=round(c, 4), boxes=nb, ok=bool(s == e["truth"]), ms=ms)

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
    app = {}
    for g in geoms[1:]:
        R = [r for r in app_rows if r["geometry"] == g]
        v = [r for r in R if r["split"] == "valid"]
        t = [r for r in R if r["split"] == "test"]
        vg = sorted(r["conf"] for r in v)
        tg = vg[int(math.floor(0.10 * len(vg)))] if vg else 0.0
        app[g] = dict(exact=sum(r["ok"] for r in R), n=len(R), valid_exact=sum(r["ok"] for r in v), valid_n=len(v),
                      test_exact=sum(r["ok"] for r in t), test_n=len(t), cutoff_valid=round(tg, 4),
                      valid_wrong_past=sum(1 for r in v if r["conf"] >= tg and not r["ok"]),
                      test_past=sum(1 for r in t if r["conf"] >= tg), test_past_exact=sum(1 for r in t if r["conf"] >= tg and r["ok"]),
                      board_digit_height_q=q3(h_eval[g]))
    x = tensor(Image.open(ev[0]["path"]).convert("RGB").resize((IMGSZ, IMGSZ), Image.BILINEAR))
    lat = {}
    for th in sorted({1, THREADS}):
        s1 = session(th)
        for _ in range(5):
            s1.run(None, {iname: x})
        ts = []
        for _ in range(50):
            t3 = time.perf_counter()
            s1.run(None, {iname: x})
            ts.append((time.perf_counter() - t3) * 1000)
        lat["ms_median50_threads_%d" % th] = round(float(np.median(ts)), 2)

    res = dict(model="YOLO11n, fine-tuned in the app's crop geometry with Ultralytics %s" % ultralytics.__version__, smoke=smoke, imgsz=IMGSZ,
               start="last.pt of reader run %s" % START_RUN, start_sha256=start_sha,
               finetune=dict(fit=FIT, margin_draw=[M_LO, M_HI], boards_per_photo=PER_PHOTO, optimizer="AdamW", lr0=LR0, beta1=BETA1,
                             warmup_epochs=WARM, warmup_bias_lr=0.0, mosaic=0.0, scale=SCALE, translate=TRANSLATE, fliplr=0.0),
               train_boards=n_board, train_photos=n_board // PER_PHOTO, train_photos_without_digits=n_empty,
               train_board_digit_height_q=ht, train_hours_budget=None if smoke else HOURS, epochs_run=epochs_run,
               train_minutes=round(train_min, 1), seed=SEED, onnx=os.path.basename(reader), onnx_mb=round(os.path.getsize(reader) / 1e6, 2),
               opset=17, input="%s float32 [1,3,%d,%d] RGB 0..1 (the vendor's box fitted into %.2f of the board, grey round it)" % (iname, IMGSZ, IMGSZ, FIT),
               output="float32 %s" % oshape, classes=names, conf_min=CONF, nms_iou=IOU, largest_number_rule=BIG, eval_n=n,
               eval_test=sum(e["split"] == "test" for e in ev), eval_valid=sum(e["split"] == "valid" for e in ev),
               exact=k, exact_pct=round(100 * k / max(1, n), 2), exact_ci95=wilson(k, n), exact_geometry="stretched",
               rejection_curve=curve, app_cutoff_from_valid=round(tau, 4), test_n=len(tst), test_accepted=len(acc_t),
               test_exact_accepted=sum(e["ok"] for e in acc_t), test_wrong_accepted=sum(not e["ok"] for e in acc_t),
               no_near_copy_in_train_n=len(far), no_near_copy_in_train_exact=sum(e["ok"] for e in far), app_geometry=app,
               ort_version=ort.__version__, torch_version=torch.__version__, **mp, **lat)
    with open(os.path.join(out, "reader_results.json"), "w", encoding="utf-8") as fh:
        json.dump(res, fh, indent=1)
    with open(os.path.join(out, "reader_reads.csv"), "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["file", "split", "truth", "read", "conf", "boxes", "ok", "ms", "near_train_bits", "md5"])
        for e in ev:
            w.writerow([e["file"], e["split"], e["truth"], e["read"], e["conf"], e["boxes"], int(e["ok"]), e["ms"], e["near_train_bits"], e["md5"]])
    with open(os.path.join(out, "app_reads.csv"), "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(app_rows[0].keys()))
        w.writeheader()
        w.writerows(app_rows)
    print("RESULT fine-tuned reader%s: %d epochs in %.0f min from run %s's last.pt on %d boards; stretched %d of %d exact; %.1f MB; %s"
          % (" (smoke)" if smoke else "", epochs_run, train_min, START_RUN, n_board, k, n, res["onnx_mb"],
             ", ".join("%s %.1f ms" % (kk.replace("ms_median50_", ""), v) for kk, v in lat.items())), flush=True)
    for g, d in app.items():
        print("RESULT %s: valid %d of %d exact, test %d of %d exact (dataset labels) | valid cut-off %.4f, %d valid wrong past it | "
              "test past it %d, %d exact | digit height on the board median %s (training boards %s)"
              % (g, d["valid_exact"], d["valid_n"], d["test_exact"], d["test_n"], d["cutoff_valid"], d["valid_wrong_past"], d["test_past"],
                 d["test_past_exact"], d["board_digit_height_q"][1], ht[1]), flush=True)


if __name__ == "__main__":
    main()
