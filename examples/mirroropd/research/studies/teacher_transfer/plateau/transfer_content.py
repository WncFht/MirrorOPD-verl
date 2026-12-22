# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Question-specific teacher transfer. CPU extraction of observable features from archived R1 answers."""

import argparse
import hashlib
import re
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

TOOLS = {
    "modular": r"\\(?:p?mod|bmod)\b|\bmodulo\b|\bcongruences?\b|\\equiv\b",
    "gcd_lcm": r"\b(?:gcd|lcm|greatest common (?:divisor|factor)|least common multiple)\b",
    "binomial": r"\\(?:[dt]?binom|choose)\b|\bbinomial (?:coefficient|theorem)|\bcombinations?\s+of\b",
    "factorial": r"\bfactorials?\b|(?:[0-9]|[nk]|\))!",
    "quadratic": r"\bquadratic formula\b|\bdiscriminant\b|\bcomplet(?:e|ing) the square\b|\bvieta",
    "factorization": r"\b(?:factoriz\w*|factoris\w*|factor(?:ing)? (?:the|this|it|out)|prime factors?)\b",
    "trigonometry": r"\b(?:sin|cos|tan|arctan|arcsin|arccos|sine|cosine|tangent)\b",
    "pythagoras": r"\bpythagor\w*",
    "coordinate": r"\b(?:slope|coordinate (?:geometry|system|plane)|distance formula|midpoint formula)\b",
    "logarithm": r"\b(?:log|ln|logarithms?)\b",
    "calculus": r"\\int\b|\b(?:derivative|differentiat\w*|integral|integrat\w*)\b",
    "probability": r"\b(?:expected value|expectation|conditional probability|bayes|"
    r"linearity of expectation|independent events)\b",
    "inclusion": r"\binclusion[\-– ]exclusion\b|\bcomplementary (?:counting|probability|event)\b",
    "induction": r"\b(?:inductive hypothesis|induction|recurrence relation)\b",
    "case_split": r"\bcase\s*(?:1|i)\b|\b(?:split|break|divide) (?:this |it )?into (?:\w+ )?cases\b",
    "enumerate": r"\b(?:brute[ \-]?force|enumerat\w*|list (?:all|out)|exhaustive search)\b",
}
DIGITS = re.compile(r"[0-9]+")
ARITH = re.compile(r"(?<![\d.])([0-9]{1,6})\s*(\\times|\\cdot|\\div|[+*/^×÷−-])\s*\{?\s*([0-9]{1,6})(?![\d.])")
ALIASES = {r"\times": "*", r"\cdot": "*", "×": "*", r"\div": "/", "÷": "/", "−": "-"}
OBS = re.compile("|".join(f"(?P<{name}>{v})" for name, v in TOOLS.items()), flags=re.I | re.ASCII)


EQUALITY = re.compile(
    r"(?<![\d.^])([1-9]\d{0,5})\s*(\\times|\\cdot|\\div|[+*/^×÷−-])\s*"
    r"\{?\s*([1-9]\d{0,5})\s*\}?\s*=\s*([1-9]\d{1,6})(?!\d|\.\d|,\d)"
)


def verified(text, omit):
    """Deduplicate exact integer identities. A true identity may still be irrelevant to the solution."""
    seen = {}
    for x, op, y, z in EQUALITY.findall(text):
        a, b, c = int(x), int(y), int(z)
        op = ALIASES.get(op, op)
        if min(a, b) < 2 or z in omit:
            continue
        correct = {"*": a * b == c, "+": a + b == c, "-": a - b == c, "/": a == b * c, "^": b <= 23 and a**b == c}
        if correct[op]:
            if op in ("+", "*") and b < a:
                a, b = b, a
            seen[f"{a}{op}{b}={c}"] = None
    return list(seen)


WORDS = re.compile(r"(?<=\d)\s+(times|multiplied by|plus|minus|divided by|to the power of)\s+(?=\d)", re.I)
WORDMAP = {"times": "*", "multiplied by": "*", "plus": "+", "minus": "-", "divided by": "/", "to the power of": "^"}
EQUAL_WORDS = re.compile(r"(?<=\d)\s+(?:is|equals|gives|is equal to|makes)\s+(?=\d)", re.I)


def inclusive(text, omit):
    """Recognize written and common English forms of the same integer equality."""
    text = WORDS.sub(lambda m: WORDMAP[m[1].lower()], text)
    text = EQUAL_WORDS.sub("=", text)
    return list(dict.fromkeys(verified(text, omit)))


def facts(text):
    expr = set()
    for x, op, y in ARITH.findall(text):
        op = ALIASES.get(op, op)
        if op in ["+", "*"] and y < x:
            x, y = y, x
        expr.add(x + op + y)
    return expr


def extract_file(item):
    import orjson
    from tokenizers import Tokenizer

    panel, name, path, tokenizer, folder = item
    tok = Tokenizer.from_file(str(tokenizer))
    p = Path(path)
    if p.is_dir():
        keys = {v["id"]: v for v in map(orjson.loads, (p / "scores.jsonl").open("rb"))}
        qs = {v["id"]: v for v in orjson.loads((p.parent / "questions.json").read_bytes())}
        p = p / "responses.jsonl"
    prompts = {}
    answers = []
    for line in p.open("rb"):
        row = orjson.loads(line)
        if panel == "online480":
            score = keys[row["id"]]
            q = row["source_id"]
            ds = row["dataset"]
            question = qs[q]
            gold = question["ground_truth"]
            hit = score["score"]
        else:
            ds = row["data_source"]
            q = row["prompt_id"]
            gold = row["gts"]
            hit = row["acc"]
        if q not in prompts:
            text = (
                tok.decode(question["prompt_ids"], skip_special_tokens=False) if panel == "online480" else row["input"]
            )
            prompts[q] = (
                set(DIGITS.findall(text + " " + str(gold))),
                facts(text),
                hashlib.sha256(text.encode()).hexdigest()[:16],
            )
        omit, printed, identity = prompts[q]
        ids = row["response_ids"]
        seq = tok.decode(ids[:1024], skip_special_tokens=False)
        short = tok.decode(ids[:256], skip_special_tokens=False)
        results = dict(
            panel=panel,
            model=name,
            task=ds,
            q=q,
            slot=row["sample_index"],
            seed=row["seed"],
            prompt=identity,
            hit=int(hit),
            stop=int(row["finish_reason"] == "stop"),
            length=len(ids),
        )
        for k, t in [(256, short), (1024, seq)]:
            nums = {v for v in DIGITS.findall(t) if 2 <= len(v) <= 7 and v not in omit}
            results["numbers" + str(k)] = sorted(nums)
            results["arithmetic" + str(k)] = sorted(facts(t) - printed)
            results["tools" + str(k)] = sorted({v.lastgroup for v in OBS.finditer(t)})
        results["verified"] = verified(seq, omit)
        results["inclusive"] = inclusive(seq, omit)
        results["first3"] = list(dict.fromkeys(v for v in DIGITS.findall(seq) if 2 <= len(v) <= 7 and v not in omit))[
            :3
        ]
        answers.append(results)
    assert len(answers) == (3120 if panel == "online480" else 2520)
    print(panel, name, len(answers), flush=True)
    dest = folder / (panel + "_" + name + ".jsonl")
    with dest.open("wb") as f:
        for a in answers:
            f.write(orjson.dumps(a) + b"\n")
    return dest


def extract(folder):
    sources = Path("../../../../mirroropd_store/analyses/opd-projection-20261216/raw/wait_sources.csv")
    tokenizer = Path(
        "../../../../model/hub/deepseek-ai--DeepSeek-R1-Distill-Qwen-1.5B/ad9f0ae0864d7fbcd1cd905e3c6c5b069cc8b562/tokenizer.json"
    )
    folder.mkdir(exist_ok=True, parents=True)
    if (folder / "sources.csv").exists():
        sources = folder / "sources.csv"
    runs = pd.read_csv(sources)
    jobs = [(r.panel, r.arm, r.path, tokenizer, folder) for r in runs.itertuples()]
    with ProcessPoolExecutor(6) as pool:
        paths = list(pool.map(extract_file, jobs))
    assert len(paths) == 59
    runs.to_csv(folder / "sources.csv", index=False)


def load_panel(folder, panel):
    import orjson

    data = pd.DataFrame([x for f in sorted(folder.glob(panel + "_*.jsonl")) for x in map(orjson.loads, f.open("rb"))])
    data["strict"] = data.hit * data.stop
    data["short8"] = data.strict * (data.length <= 8192)
    assert set(data.hit) <= {0, 1}
    assert data.groupby(["q", "slot"]).seed.nunique().max() == 1
    assert data.groupby("q").prompt.nunique().max() == 1
    assert not data.duplicated(["model", "q", "slot"]).any()
    return data.sort_values(["task", "q", "slot", "model"])


def features(data, key):
    from scipy import sparse

    if key in ["strict", "stop", "hit", "short8", "by"]:
        v = data[key].to_numpy()
        return sparse.csr_matrix(np.column_stack([v, 1 - v]))
    if key == "length":
        v = np.log2(data.length.clip(lower=1).values)
        return sparse.csr_matrix(v[:, None])
    mapping = {}
    ks = []
    ind = [0]
    for items in data[key]:
        ks.extend(mapping.setdefault(s, len(mapping)) for s in items)
        ind.append(len(ks))
    a = sparse.csr_matrix((np.ones(len(ks)), ks, ind), shape=(len(data), len(mapping)))
    den = np.sqrt(np.maximum(1, np.array(a.sum(axis=1)).ravel()))
    return a.multiply(1 / den[:, None]).tocsr()


def group_sum(x, n):
    from scipy import sparse

    assert x.shape[0] % n == 0
    return sparse.kron(sparse.eye(x.shape[0] // n), np.ones((1, n)), format="csr") @ x


def compare(lhs, rhs, n):
    # Similarity of a student and teacher. Subtract identical slot IDs before taking the mean.
    def dot(x, y):
        return np.asarray(x.multiply(y).sum(axis=1)).ravel()

    def inner(x, y):
        row = dot(x, y)
        xx = np.asarray(x.sum(axis=0)).ravel()
        yy = np.asarray(y.sum(axis=0)).ravel()
        return np.column_stack((row, x @ yy, y @ xx))

    full = inner(group_sum(lhs, n), group_sum(rhs, n))
    diag = sum(inner(lhs[j::n], rhs[j::n]) for j in range(n))
    return (full - diag) / (n * (n - 1))


def estimates(x):
    # Matrix M_ij pairs student on prompt i and teacher on prompt j.
    # x stores diag(M), row sums and column sums. Recompute the off-diagonal control after each deletion.
    size = len(x)

    def eval_size(n, trace, total):
        within = trace / n
        control = (total - trace) / (n * (n - 1))
        return np.stack([within, control, within - control], axis=-1)

    t = x[:, 0].sum()
    k = x[:, 1].sum()
    assert np.isclose(k, x[:, 2].sum(), atol=1e-8)
    base = eval_size(size, t, k)
    deleted = eval_size(size - 1, t - x[:, 0], k - x[:, 1] - x[:, 2] + x[:, 0])
    return base, deleted


def reduce(tasks):
    parts = [estimates(a) for a in tasks.values()]
    start = np.mean([a for a, b in parts], axis=0)
    var = sum((len(b) - 1) / len(b) * np.sum((b - b.mean(axis=0)) ** 2, axis=0) for a, b in parts) / len(parts) ** 2
    result = {}
    for name, x, v in zip(["own_swap", "other_q", "net"], start, np.sqrt(var), strict=True):
        result[name] = x
        result[name + "_lo"] = x - 1.96 * v
        result[name + "_hi"] = x + 1.96 * v
    return result


def designs(panel):
    near = ["justrl", "brorl", "nemotron", "deepscaler", "deepcoder"]
    larger = ["r7", "light", "skywork", "polaris"]
    if panel == "fixed64":
        return [
            (g, keys, [k + "-64" for k in keys])
            for g, keys in [
                ("all10", near + larger + ["minimath"]),
                ("same5", near),
                ("7B", larger),
                ("JP", ["justrl", "polaris"]),
            ]
        ]
    if panel == "online640":
        return [(k, ["J", "P"], ["J-" + k, "P-" + k]) for k in ["S", "T", "S0", "PM", "LM", "TM"]]
    return [(str(u), ["J", "P"], [f"J-{u}", f"P-{u}"]) for u in range(48, 481, 48)]


def summarize(folder, out):
    from itertools import permutations

    rows = []
    detail = []
    mat = []
    permutations_rows = []
    for panel in ["fixed64", "online480", "online640"]:
        data = load_panel(folder, panel)
        print(panel, len(data), flush=True)
        for feature in [
            "strict",
            "hit",
            "short8",
            "stop",
            "length",
            "tools256",
            "tools1024",
            "numbers256",
            "numbers1024",
            "arithmetic256",
            "arithmetic1024",
            "verified",
            "inclusive",
            "first3",
        ]:
            blocks = {}
            for task, g in data.groupby("task"):
                n = g.slot.nunique()
                assert len(g) == g.model.nunique() * g.q.nunique() * n
                encoded = features(g, feature)
                a = {m: encoded[k] for m, k in g.groupby("model").indices.items()}
                cache = {}
                for name, teachers, students in designs(panel):
                    num = len(teachers)
                    links = []
                    for s in students:
                        line = []
                        for t in teachers:
                            if (s, t) not in cache:
                                cache[s, t] = compare(a[s], a[t], n)
                            line.append(cache[s, t])
                        links.append(line)
                    cube = np.array(links)
                    same = np.mean([cube[i, i] for i in range(num)], axis=0)
                    different = (cube.sum(axis=(0, 1)) / num - same) / (num - 1)
                    blocks.setdefault(name, {})[task] = same - different
                    value = estimates(same - different)[0]
                    detail.append(
                        dict(
                            panel=panel,
                            group=name,
                            feature=feature,
                            task=task,
                            n_prompts=g.q.nunique(),
                            own=same[:, 0].mean(),
                            swap=different[:, 0].mean(),
                            net=value[-1],
                        )
                    )
                    if num == 5:
                        for i, s in enumerate(students):
                            for j, t in enumerate(teachers):
                                center = estimates(cube[i, j])[0]
                                mat.append(
                                    dict(
                                        feature=feature, task=task, student=s, teacher=t, raw=center[0], net=center[-1]
                                    )
                                )
            for name, block in blocks.items():
                rows.append(dict(panel=panel, group=name, feature=feature, **reduce(block)))
            if panel == "online480":
                for a, b in [("480", "144"), ("480", "48")]:
                    diff = {k: blocks[a][k] - blocks[b][k] for k in blocks[a]}
                    rows.append(dict(panel=panel, group=f"{a}-{b}", feature=feature, **reduce(diff)))
            if panel == "fixed64":
                scores = pd.DataFrame([x for x in mat if x["feature"] == feature])
                score = scores.groupby(["student", "teacher"]).net.mean().unstack()
                m = score.values
                assert list(score.index) == [col + "-64" for col in score.columns]
                vals = np.array([np.mean(m[np.arange(5), perm]) for perm in permutations(range(5))])
                permutations_rows.append(
                    dict(
                        feature=feature,
                        n_assignments=len(vals),
                        count_ge_own=int((vals >= vals[0] - 1e-12).sum()),
                        ties=int((np.abs(vals - vals[0]) < 1e-12).sum()),
                        own_value=vals[0],
                        best=vals.max(),
                        null=vals.mean(),
                    )
                )
        print("done", panel, flush=True)
    for f, records in [("swap", rows), ("swap_tasks", detail), ("assignment", permutations_rows), ("matching", mat)]:
        pd.DataFrame(records).to_csv(out / (f + ".csv"), index=False, float_format="%.10g")


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--raw", type=Path, default=Path("raw"))
    cli.add_argument("--out", type=Path, default=Path("tables"))
    cli.add_argument("--extract", action="store_true")
    args = cli.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    if args.extract:
        extract(args.raw)
    summarize(args.raw, args.out)
