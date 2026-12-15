# produce_onnx.py - the produce model as one ONNX file for the Android app: MobileNetV3-Large (timm mobilenetv3_large_100.ra_in1k)
# with the fitted linear head (models/produce_head.npz), the input scaling and the softmax inside. Two smaller copies are made and
# held to the same bar: an int8 copy (static QDQ, calibrated on 14 train photos per class, never on test) and an fp16-weights copy
# (the Conv, Gemm and MatMul weights stored as float16 and cast back to float32 when the session loads, so every sum stays float32).
# All are checked on all 3,000 held-out test photos of the Kaggle vegetable image dataset (misrakahmed/vegetable-image-dataset).
# Input "image": float32 [1, 3, 224, 224], RGB in 0..1. Output "probs": float32 [1, 15], one probability per class in labels.txt order.
# Geometry A: timm's eval transform (shorter side to 256, bicubic, centre 224), the way the head was scored in Round 1.
# Geometry B: the app's (centre square of 0.875 of the shorter side, bilinear to 224), the way the phone feeds a camera frame.
# A model passes when geometry A gets at least 2,997 of 3,000 right and at least 2,997 agree with the PyTorch run's predictions.
# The app ships the smallest copy that passes and keeps geometry B at least as good as the float32 model's (capped at 2,997).
# Use: python ml/produce_onnx.py <unzipped dataset folder> <produce_head.npz> <produce_test_predictions.csv> <out_dir> [threads]
import sys, os, json, time, csv
import numpy as np, torch, timm
from PIL import Image

src, headf, predf, out = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4]
threads = int(sys.argv[5]) if len(sys.argv) > 5 else 4
torch.set_num_threads(threads)
os.makedirs(out, exist_ok=True)

z = np.load(headf, allow_pickle=False)
W, b = z["W"].astype(np.float32), z["b"].astype(np.float32)
classes = [str(c) for c in z["classes"]]

root = None  # the dataset folder that holds test/<class> for every class
for dp, dns, _ in os.walk(src):
    if os.path.basename(dp) == "test" and all(c in dns for c in classes):
        root = os.path.dirname(dp)
        break
if root is None:
    sys.exit("no test/<class> folders under " + src)

bb = timm.create_model("mobilenetv3_large_100.ra_in1k", pretrained=True, num_classes=0).eval()
cfg = timm.data.resolve_data_config({}, model=bb)
mean, std = [float(v) for v in cfg["mean"]], [float(v) for v in cfg["std"]]


class Net(torch.nn.Module):
    def __init__(s):
        super().__init__()
        s.bb = bb
        s.head = torch.nn.Linear(W.shape[1], W.shape[0])
        s.head.weight.data = torch.from_numpy(W)
        s.head.bias.data = torch.from_numpy(b)
        s.register_buffer("mean", torch.tensor(mean, dtype=torch.float32).view(1, 3, 1, 1))
        s.register_buffer("std", torch.tensor(std, dtype=torch.float32).view(1, 3, 1, 1))

    def forward(s, x):
        return torch.softmax(s.head(s.bb((x - s.mean) / s.std)), dim=1)


net = Net().eval()
fp32 = os.path.join(out, "produce_mnv3.onnx")
how, errs = "", []
for dyn in (True, False):
    try:
        kw = dict(input_names=["image"], output_names=["probs"], opset_version=18, dynamo=dyn)
        if dyn:
            kw["external_data"] = False
        torch.onnx.export(net, (torch.rand(1, 3, 224, 224),), fp32, **kw)
        how = "torch.export (dynamo)" if dyn else "TorchScript (legacy)"
        break
    except Exception as e:
        errs.append("%s %s: %s" % ("dynamo" if dyn else "legacy", type(e).__name__, str(e)[:300].replace("\n", " ")))
if not how:
    sys.exit("EXPORT FAILED: " + " | ".join(errs))
print("exported %s, %.1f MB, by %s" % (fp32, os.path.getsize(fp32) / 1e6, how), flush=True)
with open(os.path.join(out, "labels.txt"), "w", encoding="utf-8", newline="\n") as fh:
    fh.write("\n".join(c.replace("_", " ") for c in classes) + "\n")

tfA = timm.data.create_transform(**cfg)
import torchvision.transforms as T  # noqa: E402  (timm brings torchvision)
tfA0 = T.Compose([t for t in tfA.transforms if type(t).__name__ != "Normalize"])


def prepA(im):
    return tfA0(im).unsqueeze(0).numpy().astype(np.float32)


def prepB(im):
    w, h = im.size
    s = 0.875 * min(w, h)
    l, t = (w - s) / 2, (h - s) / 2
    im = im.crop((round(l), round(t), round(l + s), round(t + s))).resize((224, 224), Image.BILINEAR)
    return (np.asarray(im, dtype=np.float32) / 255.0).transpose(2, 0, 1)[None].copy()


import onnx  # noqa: E402
from onnx import TensorProto, helper, numpy_helper  # noqa: E402
import onnxruntime as ort  # noqa: E402
from onnxruntime.quantization import CalibrationDataReader, QuantFormat, QuantType, quantize_static  # noqa: E402

calib = []
for c in classes:
    d = os.path.join(root, "train", c)
    calib += [os.path.join(d, f) for f in sorted(os.listdir(d)) if f.lower().endswith((".jpg", ".jpeg", ".png"))][:14]


class Calib(CalibrationDataReader):
    def __init__(s, paths):
        s.it = iter(paths)

    def get_next(s):
        p = next(s.it, None)
        return None if p is None else {"image": prepB(Image.open(p).convert("RGB"))}


int8 = os.path.join(out, "produce_mnv3_int8.onnx")
pre = os.path.join(out, "prep_for_int8.onnx")
qnote = ""
try:
    try:
        from onnxruntime.quantization.shape_inference import quant_pre_process
        quant_pre_process(fp32, pre)
        qin = pre
    except Exception as e:
        qin, qnote = fp32, "pre-process skipped (%s)" % type(e).__name__
    quantize_static(qin, int8, Calib(calib), quant_format=QuantFormat.QDQ, per_channel=True,
                    weight_type=QuantType.QInt8, activation_type=QuantType.QUInt8, op_types_to_quantize=["Conv", "Gemm", "MatMul"])
    print("int8 copy %.1f MB from %d train photos" % (os.path.getsize(int8) / 1e6, len(calib)), flush=True)
except Exception as e:
    qnote = (qnote + "; " if qnote else "") + "quantize failed: %s %s" % (type(e).__name__, str(e)[:300].replace("\n", " "))
    int8 = None
    print(qnote, flush=True)
if os.path.exists(pre):
    os.remove(pre)

# fp16 weights: each Conv, Gemm or MatMul weight held as a float16 initializer and cast back to float32 by a Cast node at the top of
# the graph; ONNX Runtime folds those casts when the session loads, so the arithmetic is the float32 model's and only the file shrinks.
fp16w = os.path.join(out, "produce_mnv3_fp16w.onnx")
hnote = ""
try:
    m = onnx.load(fp32)
    g = m.graph
    wnames = {n.input[1] for n in g.node if n.op_type in ("Conv", "Gemm", "MatMul") and len(n.input) > 1}
    inits, casts, nhalf, kept = [], [], 0, 0
    for it in g.initializer:
        if it.name in wnames and it.data_type == TensorProto.FLOAT:
            a = numpy_helper.to_array(it)
            if a.size and float(np.abs(a).max()) < 60000.0:
                inits.append(numpy_helper.from_array(a.astype(np.float16), it.name + "__fp16"))
                casts.append(helper.make_node("Cast", [it.name + "__fp16"], [it.name], to=TensorProto.FLOAT, name=it.name + "__cast"))
                nhalf += 1
                continue
            kept += 1
        inits.append(it)
    del g.initializer[:]
    g.initializer.extend(inits)
    nodes = list(g.node)
    del g.node[:]
    g.node.extend(casts + nodes)
    onnx.checker.check_model(m)
    onnx.save(m, fp16w)
    hnote = "%d weight tensors held in float16, %d kept in float32 (out of float16 range)" % (nhalf, kept)
    print("fp16-weights copy %.1f MB: %s" % (os.path.getsize(fp16w) / 1e6, hnote), flush=True)
except Exception as e:
    hnote = "fp16-weights copy failed: %s %s" % (type(e).__name__, str(e)[:300].replace("\n", " "))
    fp16w = None
    print(hnote, flush=True)

tp = {}
with open(predf, encoding="utf-8") as fh:
    for r in csv.DictReader(fh):
        tp[r["file"]] = r["pred"]
files = []
for ci, c in enumerate(classes):
    d = os.path.join(root, "test", c)
    for f in sorted(os.listdir(d)):
        if f.lower().endswith((".jpg", ".jpeg", ".png")):
            files.append((os.path.join(d, f), ci, "test/%s/%s" % (c, f)))
print("test photos: %d in %d classes" % (len(files), len(classes)), flush=True)


def session(path, th):
    so = ort.SessionOptions()
    so.intra_op_num_threads = th
    so.inter_op_num_threads = 1
    return ort.InferenceSession(path, so, providers=["CPUExecutionProvider"])


def check(path):
    sess = session(path, threads)
    ops = [o.version for o in onnx.load(path).opset_import if o.domain in ("", "ai.onnx")]
    r = dict(file=os.path.basename(path), mb=round(os.path.getsize(path) / 1e6, 2), opset=ops[0] if ops else None)
    nA = nB = agree = same = 0
    maxdiff, wrongA, wrongB = 0.0, [], []
    t0 = time.time()
    for i, (p, ci, rel) in enumerate(files):
        im = Image.open(p).convert("RGB")
        xa = prepA(im)
        pa = sess.run(["probs"], {"image": xa})[0][0]
        pb = sess.run(["probs"], {"image": prepB(im)})[0][0]
        ka, kb = int(pa.argmax()), int(pb.argmax())
        nA += ka == ci
        nB += kb == ci
        agree += classes[ka] == tp.get(rel, "")
        same += kb == ka
        if ka != ci:
            wrongA.append("%s -> %s" % (rel, classes[ka]))
        if kb != ci:
            wrongB.append("%s -> %s" % (rel, classes[kb]))
        if i < 64:
            with torch.inference_mode():
                pt = net(torch.from_numpy(xa)).numpy()[0]
            maxdiff = max(maxdiff, float(np.abs(pt - pa).max()))
        if i % 500 == 0:
            print("  %s %d/%d %.0f photos/s" % (r["file"], i + 1, len(files), (i + 1) / (time.time() - t0)), flush=True)
    xb = prepB(Image.open(files[0][0]).convert("RGB"))
    lat = {}
    for th in sorted({1, threads}):
        s1 = session(path, th)
        for _ in range(5):
            s1.run(["probs"], {"image": xb})
        ts = []
        for _ in range(50):
            t1 = time.perf_counter()
            s1.run(["probs"], {"image": xb})
            ts.append((time.perf_counter() - t1) * 1000)
        lat["ms_median50_threads_%d" % th] = round(float(np.median(ts)), 2)
    r.update(test_n=len(files), timm_geometry_correct=int(nA), app_geometry_correct=int(nB), agree_with_torch_predictions=int(agree),
             app_vs_timm_same_class=int(same), max_abs_prob_diff_vs_torch_first64=round(maxdiff, 6),
             wrong_timm_geometry=wrongA, wrong_app_geometry=wrongB, seconds=round(time.time() - t0, 1), **lat)
    r["pass"] = bool(nA >= 2997 and agree >= 2997)
    print("RESULT %s: %.1f MB, opset %s; timm geometry %d/%d right (%d agree with the PyTorch run), app geometry %d/%d; "
          "max prob diff %.2g; %s" % (r["file"], r["mb"], r["opset"], nA, len(files), agree, nB, len(files), maxdiff,
                                      ", ".join("%s %.1f ms" % (k.replace("ms_median50_", ""), v) for k, v in lat.items())), flush=True)
    return r


res = dict(exported_by=how, export_errors_before=errs, input="image float32 [1,3,224,224] RGB 0..1",
           output="probs float32 [1,%d]" % len(classes), classes=classes, threads=threads, calibration_train_photos=len(calib),
           int8_note=qnote, fp16w_note=hnote, ort_version=ort.__version__, torch_version=torch.__version__, timm_version=timm.__version__)
res["fp32"] = check(fp32)
res["int8"] = check(int8) if int8 else None
res["fp16w"] = check(fp16w) if fp16w else None
f, q, h = res["fp32"], res["int8"], res["fp16w"]


def fit(r):
    return bool(r and r["pass"] and r["app_geometry_correct"] >= min(2997, f["app_geometry_correct"]))


res["ship"] = "produce_mnv3_int8.onnx" if fit(q) else ("produce_mnv3_fp16w.onnx" if fit(h) else "produce_mnv3.onnx")
with open(os.path.join(out, "onnx_check.json"), "w", encoding="utf-8") as fh:
    json.dump(res, fh, indent=1)
print("RESULT ship %s (fp32 pass %s, int8 pass %s, fp16w pass %s)" % (res["ship"], f["pass"], q["pass"] if q else None,
                                                                       h["pass"] if h else None), flush=True)
sys.exit(0 if f["pass"] else 1)
