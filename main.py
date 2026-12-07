#!/usr/bin/env python3
"""
Independent check of Pangram's claim: 0% false positives on the 91 Liang et al. (2023) TOEFL essays.

Usage:
    pip install requests scipy
    export PANGRAM_API_KEY=...            # or put it in ~/.config/pangram/api_key; never hard-code it
    python main.py run       # query API, saves raw responses (resumable)
    python main.py analyze   # compute FPR + 95% CI from saved responses

Pre-registered definitions (fixed BEFORE looking at results):
    strict FP  : prediction_short != "Human"   (AI, AI-Assisted, Mixed count as FP)
    lenient FP : prediction_short == "AI"
    also reported: fraction_ai > 0.5
Primary analysis: all 91 essays (as in Liang et al.); unique texts reported alongside.
CI: exact Clopper-Pearson, two-sided 95%; one-sided 95% upper bound also reported.
Positive control: 31 GPT-3.5 college essays from the same repo -> should be flagged.
"""
import json, os, sys, time, hashlib, datetime, pathlib

REPO = "https://raw.githubusercontent.com/Weixin-Liang/ChatGPT-Detector-Bias/main/Data_and_Results"
SETS = {
    "TOEFL_real_91":        f"{REPO}/Human_Data/TOEFL_real_91/data.json",          # human, non-native
    "CollegeEssay_gpt3_31": f"{REPO}/GPT_Data/CollegeEssay_gpt3_31/data.json",     # AI positive control
}
OUT = pathlib.Path("pangram_results")
REST_URL = "https://text.api.pangram.com/v3"
LABELS = {"Human", "AI", "AI-Assisted", "Mixed"}
REQUIRED = ("prediction_short", "fraction_ai", "version")


class Fatal(Exception):
    """Error that retrying cannot fix (auth, credits, bad request)."""


def load_set(name):
    cache = OUT / f"{name}.data.json"
    if not cache.exists():
        import requests
        r = requests.get(SETS[name], timeout=30); r.raise_for_status()
        cache.write_bytes(r.content)
    data = json.loads(cache.read_text())
    return [d["document"] if isinstance(d, dict) else d for d in data]


def load_key():
    key = os.environ.get("PANGRAM_API_KEY")
    if not key:
        f = pathlib.Path(os.environ.get("PANGRAM_API_KEY_FILE", "~/.config/pangram/api_key")).expanduser()
        if f.is_file():
            key = f.read_text().strip()
    if not key:
        sys.exit("No key: set PANGRAM_API_KEY, or put it in ~/.config/pangram/api_key "
                 "(or point PANGRAM_API_KEY_FILE to your file).")
    return key


def make_client():
    import requests
    key = load_key()

    def call(t):
        try:
            r = requests.post(REST_URL, headers={"x-api-key": key}, json={"text": t}, timeout=120)
        except requests.RequestException as e:
            raise RuntimeError(f"network: {e}")
        if r.status_code == 429 or r.status_code >= 500:
            raise RuntimeError(f"HTTP {r.status_code}: {r.text[:200]}")
        if r.status_code != 200:
            raise Fatal(f"HTTP {r.status_code}: {r.text[:200]}")
        res = r.json()
        missing = [k for k in REQUIRED if k not in res]
        if missing or res["prediction_short"] not in LABELS:
            raise Fatal(f"unexpected response schema (missing {missing}, "
                        f"prediction_short={res.get('prediction_short')!r}); keys: {sorted(res)}")
        return res
    return call


def run():
    OUT.mkdir(exist_ok=True)
    predict = make_client()
    for name in SETS:
        texts = load_set(name)
        rawdir = OUT / name; rawdir.mkdir(exist_ok=True)
        for i, t in enumerate(texts):
            f = rawdir / f"{i:03d}.json"
            if f.exists():
                continue  # resumable; never re-bill
            for attempt in range(4):
                try:
                    res = predict(t); break
                except Fatal as e:
                    sys.exit(f"{name}[{i}] fatal, stopping: {e}")
                except Exception as e:
                    print(f"{name}[{i}] error: {e}; retry {attempt+1}")
                    if attempt < 3:
                        time.sleep(2 ** attempt)
            else:
                print(f"{name}[{i}] FAILED after retries, skipping (will show as missing)"); continue
            f.write_text(json.dumps({
                "index": i,
                "sha256": hashlib.sha256(t.encode()).hexdigest(),
                "words": len(t.split()),
                "queried_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
                "client": "rest",
                "endpoint": REST_URL,
                "response": res,
            }, ensure_ascii=False, indent=1))
            print(f"{name}[{i}] {res['prediction_short']} fraction_ai={res['fraction_ai']:.3g}")
            time.sleep(0.3)


def clopper_pearson(k, n, a=0.05):
    from scipy.stats import beta
    lo = 0.0 if k == 0 else beta.ppf(a / 2, k, n - k + 1)
    hi = 1.0 if k == n else beta.ppf(1 - a / 2, k + 1, n - k)
    one_sided_hi = 1.0 if k == n else beta.ppf(1 - a, k + 1, n - k)
    return lo, hi, one_sided_hi


def analyze():
    for name in SETS:
        expected = len(load_set(name))
        rows = [json.loads(p.read_text()) for p in sorted((OUT / name).glob("*.json"))]
        if not rows:
            print(f"{name}: no results"); continue
        bad = [r["index"] for r in rows
               if any(k not in r["response"] for k in REQUIRED)
               or r["response"]["prediction_short"] not in LABELS]
        if bad:
            sys.exit(f"{name}: responses with unexpected schema at indices {bad}; refusing to compute FPR")
        n = len(rows)
        missing = sorted(set(range(expected)) - {r["index"] for r in rows})
        ps = [r["response"]["prediction_short"] for r in rows]
        fa = [r["response"]["fraction_ai"] for r in rows]
        versions = sorted({str(r["response"]["version"]) for r in rows})
        flags = {
            "strict (!= Human)": [p != "Human" for p in ps],
            "lenient (== AI)":   [p == "AI" for p in ps],
            "fraction_ai > 0.5": [x > 0.5 for x in fa],
        }
        # duplicates (dataset has e.g. #46 == #51): check consistency, report unique-text rate too
        groups = {}
        for i, r in enumerate(rows):
            groups.setdefault(r["sha256"], []).append(i)
        dups = [g for g in groups.values() if len(g) > 1]
        is_toefl = "TOEFL" in name
        rate_name = "FPR" if is_toefl else "flag rate (want high)"

        print(f"\n=== {name}: responses {n}/{expected}, unique texts {len(groups)}, model version(s): {versions}")
        if missing:
            print(f"  !! MISSING responses for essay numbers (1-based): {[m + 1 for m in missing]}")
        print("  labels:", dict(sorted({k: ps.count(k) for k in set(ps)}.items())))
        for g in dups:
            same = len({ps[i] for i in g}) == 1 and len({round(fa[i], 6) for i in g}) == 1
            print(f"  duplicate essays {[rows[i]['index'] + 1 for i in g]}: "
                  f"{'identical predictions' if same else 'DIFFERENT predictions: ' + str([(ps[i], fa[i]) for i in g])}")
        for label, fl in flags.items():
            k = sum(fl); lo, hi, hi1 = clopper_pearson(k, n)
            ku = sum(fl[g[0]] for g in groups.values()); nu = len(groups)
            print(f"  {label:20s} {rate_name}: {k}/{n} = {k/n:.1%}  95% CI [{lo:.1%}, {hi:.1%}]"
                  f"  one-sided 95% upper {hi1:.1%}   | unique: {ku}/{nu} = {ku/nu:.1%}")
        if is_toefl:
            flagged = [(r["index"] + 1, p, round(x, 3)) for r, p, x in zip(rows, ps, fa) if p != "Human" or x > 0.5]
            print("  flagged essays (number, label, fraction_ai):", flagged or "none")
            print(f"  max fraction_ai: {max(fa):.3g}")


if __name__ == "__main__":
    {"run": run, "analyze": analyze}.get(sys.argv[1] if len(sys.argv) > 1 else "", lambda: print(__doc__))()
