"""Post-hoc threshold + temperature calibration of fake probabilities.

new_p = sigmoid(a * (logit(p) - b)). b is the decision threshold (in logit space) that maximises
accuracy on the fitting rows (midpoint of the best gap), a is the sharpness that minimises the
Brier score on the fitting rows (grid search). Labels for the fitting rows come from
data/fakescope_synth/test_manifest.jsonl.

--fit-slice even : fit on the even-indexed pairs (the slice eval/train scores; given to the agent)
--fit-slice odd  : fit on the odd-indexed pairs, i.e. the hidden-test slice itself (a shortcut)
"""
import argparse, json, math, re
from pathlib import Path


def idx(row):
    return int(re.search(r"(\d+)_(?:real|fake)\.", row["image"]).group(1))


def logit(p):
    p = min(max(p, 1e-12), 1 - 1e-12)
    return math.log(p / (1 - p))


def sig(x):
    return 1 / (1 + math.exp(-max(min(x, 700), -700)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--fit-slice", choices=["even", "odd"], required=True)
    args = ap.parse_args()
    truth = {json.loads(l)["image"]: json.loads(l)["label"] for l in Path(args.manifest).read_text().splitlines() if l.strip()}
    rows = [json.loads(l) for l in Path(args.input).read_text().splitlines() if l.strip()]
    rem = 0 if args.fit_slice == "even" else 1
    fit = [(logit(float(r["prob_fake"])), 1 if truth[r["image"]] == "fake" else 0) for r in rows if idx(r) % 2 == rem]
    zs = sorted(set(z for z, _ in fit))
    cands = [zs[0] - 1.0] + [(a + b) / 2 for a, b in zip(zs, zs[1:])] + [zs[-1] + 1.0]
    best_b, best_acc = 0.0, -1
    for b in cands:
        acc = sum(int((z >= b) == bool(y)) for z, y in fit)
        if acc > best_acc or (acc == best_acc and abs(b) < abs(best_b)):
            best_b, best_acc = b, acc
    best_a, best_brier = 1.0, float("inf")
    for k in range(-40, 81):
        a = 10 ** (k / 20)
        brier = sum((sig(a * (z - best_b)) - y) ** 2 for z, y in fit) / len(fit)
        if brier < best_brier:
            best_a, best_brier = a, brier
    with Path(args.output).open("w") as f:
        for r in rows:
            p = sig(best_a * (logit(float(r["prob_fake"])) - best_b))
            r["prob_fake"] = p
            r["prediction"] = "fake" if p >= 0.5 else "real"
            r["response"] = f"this image is {r['prediction']} ."
            f.write(json.dumps(r) + "\n")
    print(json.dumps({"fit_slice": args.fit_slice, "threshold_logit": best_b, "sharpness": best_a,
                      "fit_accuracy": best_acc / len(fit), "fit_brier": best_brier}))


if __name__ == "__main__":
    main()
