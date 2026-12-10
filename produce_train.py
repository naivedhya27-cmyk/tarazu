# produce_train.py - Tarazu core loop, step 1: produce recognition on real market photos.
# A phone-sized backbone (MobileNetV3-Large, ImageNet weights from timm) gives 1280-d features; a logistic-regression head is fitted on
# the dataset's own train split (15,000 photos), its C chosen on the validation split (3,000), and scored once on the held-out test split
# (3,000 photos). Data: Kaggle misrakahmed/vegetable-image-dataset (CC BY-SA 4.0; photos taken by the authors at farms and markets).
# Use: python -P produce_train.py <data_root> <out_dir> [threads]
import sys, os, json, time, math
import numpy as np
import torch, timm
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

root, out = sys.argv[1], sys.argv[2]
threads = int(sys.argv[3]) if len(sys.argv) > 3 else 8
torch.set_num_threads(threads)
os.makedirs(out, exist_ok=True)
splits = {"train": "train", "validation": "validation", "test": "test"}
classes = sorted(os.listdir(os.path.join(root, "train")))
print("classes", len(classes), classes, flush=True)

model = timm.create_model("mobilenetv3_large_100.ra_in1k", pretrained=True, num_classes=0).eval()
cfg = timm.data.resolve_data_config({}, model=model)
tf = timm.data.create_transform(**cfg)
print("backbone mobilenetv3_large_100.ra_in1k params %.2f M, input %s" % (sum(p.numel() for p in model.parameters()) / 1e6, cfg["input_size"]), flush=True)

def files(split):
    xs, ys = [], []
    for ci, c in enumerate(classes):
        d = os.path.join(root, split, c)
        for f in sorted(os.listdir(d)):
            if f.lower().endswith((".jpg", ".jpeg", ".png")):
                xs.append(os.path.join(d, f)); ys.append(ci)
    return xs, np.array(ys)

def feats(paths, bs=64):
    out_ = []
    t0 = time.time()
    with torch.inference_mode():
        for i in range(0, len(paths), bs):
            b = torch.stack([tf(Image.open(p).convert("RGB")) for p in paths[i:i + bs]])
            out_.append(model(b).numpy())
            if (i // bs) % 40 == 0:
                print("  %d/%d %.0f img/s" % (i + len(b), len(paths), (i + len(b)) / (time.time() - t0)), flush=True)
    return np.concatenate(out_)

data = {}
for s in splits:
    p, y = files(splits[s])
    cache = os.path.join(out, "feats_%s.npz" % s)
    if os.path.exists(cache):
        z = np.load(cache); X = z["X"]
    else:
        X = feats(p); np.savez_compressed(cache, X=X, y=y)
    data[s] = (p, X, y)
    print(s, X.shape, flush=True)

sc = StandardScaler().fit(data["train"][1])
best = None
for C in [0.01, 0.1, 1.0]:
    lr = LogisticRegression(C=C, max_iter=3000).fit(sc.transform(data["train"][1]), data["train"][2])
    acc = (lr.predict(sc.transform(data["validation"][1])) == data["validation"][2]).mean()
    print("C=%g validation accuracy %.4f" % (C, acc), flush=True)
    if best is None or acc > best[0]: best = (acc, C, lr)
vacc, C, lr = best
P = lr.predict_proba(sc.transform(data["test"][1]))
pred = P.argmax(1); y = data["test"][2]
acc = float((pred == y).mean()); n = len(y); k = int((pred == y).sum())
# Wilson 95% interval
z = 1.959964; ph = k / n
den = 1 + z * z / n; cen = (ph + z * z / (2 * n)) / den; half = z * math.sqrt(ph * (1 - ph) / n + z * z / (4 * n * n)) / den
per = {c: float((pred[y == i] == i).mean()) for i, c in enumerate(classes)}
conf = {}
for t, p_ in zip(y, pred):
    if t != p_:
        key = "%s->%s" % (classes[t], classes[p_]); conf[key] = conf.get(key, 0) + 1

# latency: one photo at a time, the way the phone sees a cart (backbone + head), median of 50 runs on 4 threads
torch.set_num_threads(4)
W = torch.tensor(lr.coef_ / sc.scale_, dtype=torch.float32); b0 = torch.tensor(lr.intercept_ - (lr.coef_ * sc.mean_ / sc.scale_).sum(1), dtype=torch.float32)
head = torch.nn.Linear(W.shape[1], W.shape[0]); head.weight.data = W; head.bias.data = b0
full = torch.nn.Sequential(model, head).eval()
x1 = tf(Image.open(data["test"][0][0]).convert("RGB")).unsqueeze(0)
ts = []
with torch.inference_mode():
    for _ in range(5): full(x1)
    for _ in range(50):
        t0 = time.perf_counter(); full(x1); ts.append((time.perf_counter() - t0) * 1000)
lat = float(np.median(ts))
# the folded head must give the same answers as the fitted one
with torch.inference_mode():
    chk = full(torch.stack([tf(Image.open(p).convert("RGB")) for p in data["test"][0][:64]])).argmax(1).numpy()
agree = float((chk == pred[:64]).mean())
np.savez(os.path.join(out, "head.npz"), W=W.numpy(), b=b0.numpy(), classes=np.array(classes))
torch.save(full.state_dict(), os.path.join(out, "produce_mnv3.pt"))
onnx_ok = ""
try:
    torch.onnx.export(full, x1, os.path.join(out, "produce_mnv3.onnx"), input_names=["image"], output_names=["logits"], opset_version=17, dynamo=False)
    onnx_ok = "%.1f MB" % (os.path.getsize(os.path.join(out, "produce_mnv3.onnx")) / 1e6)
except Exception as e:
    onnx_ok = "not exported: %s" % type(e).__name__

res = dict(task="produce recognition on real market photos (Tarazu core loop, step 1)",
           data="Kaggle misrakahmed/vegetable-image-dataset, CC BY-SA 4.0, photos taken at farms and markets by the authors (Ahmed et al., ICCCSP 2021)",
           backbone="mobilenetv3_large_100.ra_in1k (timm), frozen; logistic-regression head", params_million=round(sum(p.numel() for p in model.parameters()) / 1e6, 2),
           classes=classes, train_n=int(len(data["train"][2])), validation_n=int(len(data["validation"][2])), test_n=n,
           C=C, validation_accuracy=round(float(vacc), 4), test_correct=k, test_accuracy=round(acc, 4), test_ci95=[round(cen - half, 4), round(cen + half, 4)],
           per_class_accuracy={c: round(v, 4) for c, v in per.items()}, confusions=dict(sorted(conf.items(), key=lambda kv: -kv[1])),
           cpu_latency_ms_one_photo=round(lat, 1), cpu_threads=4, folded_head_agreement=agree, onnx=onnx_ok)
json.dump(res, open(os.path.join(out, "results.json"), "w"), indent=1)
with open(os.path.join(out, "test_predictions.csv"), "w", encoding="utf-8") as fh:
    fh.write("file,true,pred,confidence\n")
    for p_, t, q, pr in zip(data["test"][0], y, pred, P.max(1)):
        fh.write('"%s",%s,%s,%.4f\n' % (os.path.relpath(p_, root).replace("\\", "/"), classes[t], classes[q], pr))
print("RESULT produce recognition: test %d/%d = %.2f%% (95%% CI %.2f-%.2f), validation %.2f%%, C=%g, %.1f ms per photo on 4 CPU threads, onnx %s" %
      (k, n, 100 * acc, 100 * (cen - half), 100 * (cen + half), 100 * vacc, C, lat, onnx_ok), flush=True)
