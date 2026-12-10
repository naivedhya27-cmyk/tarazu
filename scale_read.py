# scale_read.py - Tarazu core loop, step 2: read the number on a real digital display photo with a small on-device-class vision model.
# Model: Qwen3.5 (0.8B or 2B, local copy), greedy decoding, no thinking. Input list: a CSV with columns file,truth (truth may be empty).
# Use: python -P scale_read.py <model_dir> <list.csv> <out.csv> [threads] [max_n] [prompt_kind]
import sys, os, csv, time, re
# CPU run: keep transformers on its pure-PyTorch gated-delta path (the installed fla/causal_conv1d kernels need CUDA via triton)
for _m in ("fla", "causal_conv1d"):
    sys.modules[_m] = None
os.environ["USE_HUB_KERNELS"] = "NO"
import torch
from PIL import Image
from transformers import AutoProcessor, AutoModelForImageTextToText

model_dir, lst, out = sys.argv[1], sys.argv[2], sys.argv[3]
threads = int(sys.argv[4]) if len(sys.argv) > 4 else 8
max_n = int(sys.argv[5]) if len(sys.argv) > 5 else 10 ** 9
kind = sys.argv[6] if len(sys.argv) > 6 else "display"
torch.set_num_threads(threads)
PROMPTS = {
    "display": "Read the largest number on the digital display in this photo. Copy its digits exactly as shown, with a decimal point only where one is shown, and add no digits. Reply with the number only.",
    "scale": "This is a shop weighing scale. Read the WEIGHT on its digital display, in kg. Copy the digits exactly as shown, with the decimal point where it is shown. Reply with the number only.",
    "triple": "This is a shop weighing scale with three displays: rate per kg, weight in kg, and total price. Read all three exactly as shown. Reply only as JSON: {\"rate\": <number>, \"weight\": <number>, \"total\": <number>}",
}
prompt = PROMPTS[kind]
t0 = time.time()
proc = AutoProcessor.from_pretrained(model_dir)
model = AutoModelForImageTextToText.from_pretrained(model_dir, dtype=torch.float32).eval()
print("model loaded in %.1f s: %s" % (time.time() - t0, os.path.basename(os.path.dirname(os.path.dirname(model_dir)))), flush=True)
rows = list(csv.DictReader(open(lst, encoding="utf-8")))[:max_n]
num_rx = re.compile(r"\d+(?:[.,]\d+)?")
with open(out, "w", newline="", encoding="utf-8") as fh:
    w = csv.writer(fh); w.writerow(["file", "truth", "raw", "read", "seconds"])
    for i, r in enumerate(rows):
        img = Image.open(r["file"]).convert("RGB")
        msgs = [{"role": "user", "content": [{"type": "image", "image": img}, {"type": "text", "text": prompt}]}]
        t1 = time.time()
        inp = proc.apply_chat_template(msgs, add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="pt", enable_thinking=False)
        with torch.inference_mode():
            g = model.generate(**inp, max_new_tokens=16, do_sample=False)
        raw = proc.batch_decode(g[:, inp["input_ids"].shape[1]:], skip_special_tokens=True)[0].strip()
        m = num_rx.search(raw.replace(" ", ""))
        val = m.group(0).replace(",", ".") if m else ""
        dt = time.time() - t1
        w.writerow([r["file"], r.get("truth", ""), raw.replace("\n", " "), val, "%.2f" % dt]); fh.flush()
        if i < 5 or i % 20 == 0:
            print("%d/%d truth=%s read=%s (%.1f s) raw=%r" % (i + 1, len(rows), r.get("truth", ""), val, dt, raw[:40]), flush=True)
print("RESULT done %d photos in %.0f s" % (len(rows), time.time() - t0), flush=True)
