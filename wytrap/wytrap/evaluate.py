"""Evaluate wytrap outputs against IMAGE-LEVEL labels (no boxes).

Companion to scripts/eval_pipeline.py for datasets like LILA Idaho Camera
Traps, whose labels are per sequence and carry no bounding boxes. Two
questions are answered:

  1. Detection as presence/absence. For every image, "did wytrap produce
     at least one animal box at det_score >= t?" (any quality tag) is scored
     against "does the label name an animal?". Swept over t. Empty images, camera-problem
     labels (snow on lens, ...), humans and vehicles all count as negatives
     (the detector only keeps 'animal' boxes), and false-positive rate is
     also reported per negative type and per location.

  2. Classification given the image. Among animal-labelled images with at
     least one detection, an image-level species is derived from the boxes
     (--agg max_score: the highest-det_score box wins; --agg vote: sum of
     det_score*cls_score per label) and compared with the label after both
     sides pass through taxonomy.IDAHO_EVAL_MERGES. Top-1 / top-k accuracy,
     confusion matrix, per-class precision/recall, accuracy-vs-coverage over
     a cls_score floor, and splits by hour-of-day and wytrap quality tag.

  With --sequence-level, frames are grouped by seq_id first: a sequence is
  "detected" if any frame is, and its label vote pools every frame's boxes.
  Use it with subsets fetched via --whole-sequences to soften the
  sequence-label-on-empty-frame noise.

  Labels on both sides go through the same mapping: with --vocab the
  ground truth is resolved to a vocabulary node too (by label, common name
  or scientific name, any case), so "Mule Deer", "mule deer" and
  "Odocoileus hemionus" all land on the node the predictions use. Images
  whose labels list is empty (unreviewed `wytrap ingest` output) are
  skipped unless --unlabelled empty.

  --pred may be one run folder, or a folder holding several (a deploy
  output/<camera>/ or the whole output/). Run folders with the same name
  are one model: their records are pooled across cameras and each model
  is scored on its own, into <out>/<model>/, followed by comparison.csv,
  per_image_by_model.csv and confusion_matrices.png (one panel per model,
  each in the model's own vocabulary, rows in one order) in <out>.

Usage:
    wytrap eval \\
        --labels /path/to/labels.json \\
        --pred   /path/to/output-wytrap \\
        [--out   /path/to/output-wytrap/eval] \\
        [--det-threshold 0.50] [--agg max_score|vote] [--quality ok|all] \\
        [--sequence-level] [--no-merge] [--top-ks 1,3,5]

    wytrap eval --labels DATA/labels.json --pred DATA/output --vocab taxonomy/wyoming_vocab.csv

  Models name taxa at different resolutions. When a model's only class for
  several vocabulary nodes is a coarser one (an AddaxAI "deer" class, genus
  Odocoileus, over the mule deer and white-tailed deer nodes), that class is
  the finest it can say there: its predictions are reported as a named
  group, "deer (genus Odocoileus)", not as a roll-up, and scored by
  `top1_at_model_resolution` as correct when the group contains the true
  node. `top1` stays strict (the node itself) so models remain comparable.
  A coarse prediction from a model that also has the finer classes
  (SpeciesNet's "odocoileus species" beside "mule deer") is a hedge and stays
  a roll-up. The model's classes come from the run's classes.json, or for
  older runs are rebuilt from the model its manifest.json names; only when
  neither is possible are they guessed from the records, with a warning.

Writes <out>/metrics.json, per_image.csv, confusion_matrix.csv/.png (rows:
ground-truth classes; columns: the same classes, then
the most frequent other predictions, roll-ups pooled as "rolled up", the
rest as "other"; both sides in the model's vocabulary, so a group is a row
and its hits sit on the diagonal),
confusion_matrix_full.csv (every predicted label), eval.log.
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import sys
from collections import Counter, defaultdict
from pathlib import Path

from wytrap.io import load_record
from wytrap.taxonomy import IDAHO_EVAL_MERGES
from wytrap.vocab import Vocab

log = logging.getLogger("wytrap.eval_image")

# Labels that mean "no animal should be detected". Everything else in the
# labels file is treated as an animal class.
NEGATIVE_LABELS = {
    "empty", "human", "vehicle",
    "snow on lens", "foggy lens", "vegetation obstruction", "malfunction",
    "misdirected", "foggy weather", "lens obscured", "sun", "tilted",
    # deployment reviews
    "person", "people", "car", "truck", "semi", "atv", "motorcycle", "bicycle",
}
# Labels that say the reviewer could not tell: such images are left out.
EXCLUDE_LABELS = {"uncertain", "unknown", "unidentified", "unidentifiable", "unsure"}

# Words reviewers use that are not vocabulary labels. Each maps to the
# vocabulary labels it may mean: one label renames the ground truth; several
# make it a group, and a prediction of any member counts as correct (the
# reviewer did not say which). A "rank:name" entry stands for every label
# inside that taxon. Entries naming labels the loaded vocabulary lacks are
# dropped. Extend or override with --gt-aliases.
DEFAULT_GT_ALIASES: dict[str, list[str]] = {
    "sheep": ["domestic sheep", "bighorn sheep"],
    "cattle": ["domestic cattle"], "cow": ["domestic cattle"],
    "dog": ["domestic dog"],
    "cat": ["domestic cat"], "house cat": ["domestic cat"],
    "goat": ["domestic goat", "mountain goat"],
    "deer": ["genus:odocoileus"],
    "rabbit": ["family:leporidae"], "hare": ["family:leporidae"],
    "magpie": ["corvid"], "crow": ["corvid"], "raven": ["corvid"],
    "porcupine": ["north american porcupine"],
    "badger": ["american badger"],
    "grizzly": ["brown bear"], "grizzly bear": ["brown bear"],
    "bird": ["class:aves"],
}
DEFAULT_DET_SWEEP = [0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95]
DEFAULT_CLS_SWEEP = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]


# --------------------------------------------------------------------------
# loading
# --------------------------------------------------------------------------

def load_labels(path: Path) -> list[dict]:
    d = json.loads(path.read_text())
    return d["images"]


def find_runs(root: Path, max_depth: int) -> list[Path]:
    """Run folders (holding all_records.jsonl) at most `max_depth` below root.
    A run folder is not searched further; eval output folders are skipped."""
    found: list[Path] = []

    def walk(d: Path, depth: int) -> None:
        if (d / "all_records.jsonl").is_file():
            found.append(d)
            return
        if depth >= max_depth:
            return
        try:      # a folder can vanish mid-scan (a job rewriting it, a flaky mount)
            subdirs = sorted(p for p in d.iterdir() if p.is_dir()
                             and not p.name.startswith((".", "eval")) and p.name not in ("images", "drawn"))
        except OSError as e:
            log.warning("skip %s: %s", d, e)
            return
        for s in subdirs:
            walk(s, depth + 1)

    walk(root, 0)
    return found


def group_runs(runs: list[Path]) -> dict[str, list[Path]]:
    """Run folders with the same name are the same model on different cameras
    (deploy layout output/<camera>/<model>/): pool them."""
    groups: dict[str, list[Path]] = defaultdict(list)
    for r in runs:
        groups[r.name].append(r)
    return dict(sorted(groups.items()))


def load_predictions(pred_dirs: Path | list[Path]) -> dict[str, dict]:
    """Map the last two path components ('loc_x/file.jpg') -> record dict.
    Several run folders (one model, several cameras) are pooled."""
    dirs = [pred_dirs] if isinstance(pred_dirs, Path) else list(pred_dirs)
    recs: dict[str, dict] = {}
    if all((d / "all_records.jsonl").exists() for d in dirs):
        for d in dirs:
            jsonl = d / "all_records.jsonl"
            n0 = len(recs)
            for line in jsonl.read_text().splitlines():
                if line.strip():
                    r = json.loads(line)
                    recs[_key(r["image_path"])] = r
            log.info("loaded %d records from %s", len(recs) - n0, jsonl)
        return recs
    pred_dir = dirs[0]
    n = 0
    for p in pred_dir.rglob("*.json"):
        if "eval" in p.parts or p.name in ("manifest.json", "labels.json"):
            continue
        try:
            r = load_record(p)
        except Exception as e:  # noqa: BLE001
            log.warning("skip %s: %s", p, e)
            continue
        d = {"image_path": r.image_path, "image_size": r.image_size,
             "error": r.error,
             "detections": [vars(x) for x in r.detections]}
        recs[_key(d["image_path"])] = d
        n += 1
    log.info("loaded %d per-image JSONs from %s", n, pred_dir)
    return recs


def _key(image_path: str) -> str:
    parts = Path(image_path).parts
    return "/".join(parts[-2:]) if len(parts) >= 2 else parts[-1]


# --------------------------------------------------------------------------
# per-image reduction
# --------------------------------------------------------------------------

def merged(name: str, merges: dict[str, str]) -> str:
    return merges.get(name, name)


VOCAB: Vocab | None = None   # set from --vocab; replaces string merges
RELATION_COUNTS: Counter = Counter()
# The model being scored: coarse taxa that are its finest name for several
# nodes, (rank, taxon) -> display label, and display label -> nodes spanned.
MODEL_GROUPS: dict[tuple[str, str], str] = {}
GROUP_MEMBERS: dict[str, list[str]] = {}
UNNAMEABLE: list[str] = []      # vocabulary nodes the scored model has no class for


def group_display(rank: str, taxon: str, common: str = "") -> str:
    """'deer (genus Odocoileus)'; just 'genus Odocoileus' without a common name."""
    sci = f"{rank} {taxon.capitalize()}"
    common = (common or "").strip()
    return f"{common} ({sci})" if common and common.lower() != taxon.lower() else sci


def _model_classes(dirs: list[Path]) -> tuple[dict[str, dict] | None, str]:
    """The classes the scored model could output, code -> lineage, and where
    they came from: the run's classes.json, else rebuilt from the model named
    in its manifest.json (AddaxAI taxonomy.csv restricted to the recorded
    candidate set; SpeciesNet's label file, restricted to the vocabulary when
    the run was). None when neither works."""
    for d in dirs:
        f = d / "classes.json"
        if f.is_file():
            try:
                return json.loads(f.read_text()), "classes.json"
            except ValueError:
                pass
    man = None
    for d in dirs:
        try:
            man = json.loads((d / "manifest.json").read_text()).get("classifier")
        except (OSError, ValueError):
            continue
        if man:
            break
    if not man:
        return None, ""
    kind, model = man.get("classifier", ""), man.get("model")
    try:
        if kind == "bioclip":
            return {}, "BioCLIP (species prompts only)"
        if kind == "addax" and model:
            from wytrap.classifiers.addax import load_label_map, load_model_dir
            _, lins = load_label_map(load_model_dir(model))
            cand = man.get("candidate_set")
            if isinstance(cand, list):
                lins = {c: l for c, l in lins.items() if c in set(cand)}
            return lins, f"rebuilt from {model}"
        if kind.startswith("speciesnet") and model:
            from speciesnet.utils import ModelInfo
            from wytrap.taxonomy import speciesnet_lineage
            with open(ModelInfo(model).classifier_labels, encoding="utf-8") as f:
                lins = {l.strip(): speciesnet_lineage(l.strip()) for l in f if l.strip()}
            how = f"rebuilt from {model}"
            if man.get("vocab"):
                # the run was restricted; today's vocabulary stands in for the one it used
                cand = VOCAB.candidate_classes(lins)
                lins = {c: l for c, l in lins.items() if c in cand}
                how += ", restricted to --vocab"
            return lins, how
    except Exception as e:  # noqa: BLE001 - model files unreachable: fall back
        log.warning("could not rebuild the %s classes of %s (%s: %s)", kind, model,
                    type(e).__name__, e)
    return None, ""


def _inferred_groups(preds: dict[str, dict]) -> dict[tuple[str, str], list[str]]:
    """For runs without them in the manifest: coarse taxa the model predicts
    whose nodes it never names, at top-1 or anywhere in any top-k."""
    coarse: set[tuple[str, str]] = set()
    named: set[str] = set()

    def see(lineage, scientific, common):
        lab, rel = VOCAB.resolve(lineage=lineage, scientific=scientific, common=common)
        if lab is not None and rel in ("exact", "finer"):
            named.add(lab)
        elif rel == "coarser":
            rn = VOCAB.pred_rank_name(lineage, scientific)
            if rn:
                coarse.add(rn)

    for rec in preds.values():
        for d in rec.get("detections") or []:
            if d.get("det_label", "animal") != "animal":
                continue
            see(d.get("lineage"), d.get("scientific_label"), d.get("fine_label"))
            for e in d.get("topk") or []:
                see(e.get("lineage"), e.get("scientific"), e.get("common"))
    return VOCAB.groups_for(named, coarse)


def set_model_groups(dirs: list[Path], preds: dict[str, dict]) -> dict[str, list[str]]:
    """Find the scored model's groups and name them after the model's own
    label for the class (its records' fine_label, e.g. 'deer')."""
    MODEL_GROUPS.clear()
    GROUP_MEMBERS.clear()
    UNNAMEABLE.clear()
    if VOCAB is None:
        return {}
    lins, source = _model_classes(dirs)
    if lins is not None:
        groups = VOCAB.resolution_groups(lins)
        if lins:
            named = {lab for lin in lins.values()
                     for lab, rel in [VOCAB.resolve_lineage(lin)] if lab and rel in ("exact", "finer")}
            named |= {lab for labs in groups.values() for lab in labs}
            UNNAMEABLE[:] = [l for l in VOCAB.labels if l not in named]
    else:
        groups = _inferred_groups(preds)
        source = "GUESSED from the records (no classes.json, model files unreachable)"
        if groups:
            log.warning("model resolution groups guessed from the records: a coarse taxon "
                        "the model never named anything under here, which can also be a "
                        "class it simply never needed on this data")
    common: dict[tuple[str, str], Counter] = defaultdict(Counter)
    for rec in preds.values():
        for d in rec.get("detections") or []:
            rn = VOCAB.pred_rank_name(d.get("lineage"), d.get("scientific_label"))
            if rn in groups:
                common[rn][d.get("fine_label") or d.get("label") or ""] += 1
    for rn, labels in groups.items():
        name = common[rn].most_common(1)[0][0] if common[rn] else ""
        disp = group_display(*rn, name)
        MODEL_GROUPS[rn] = disp
        GROUP_MEMBERS[disp] = labels
    if GROUP_MEMBERS:
        log.info("model resolution groups (%s): %s", source, "; ".join(
            f"{g} = {' + '.join(m)}" for g, m in GROUP_MEMBERS.items()))
    return dict(GROUP_MEMBERS)


def in_group(pred: str | None, gt: str) -> bool:
    """`pred` is one of the model's groups and contains the true node(s)."""
    members = GROUP_MEMBERS.get(pred or "")
    return bool(members) and all(g in members for g in GT_GROUPS.get(gt, [gt]))


def model_label(gt: str) -> str:
    """The ground truth in the scored model's vocabulary: the model's group
    containing it ('deer (genus Odocoileus)' for a mule deer), else itself."""
    for disp, members in GROUP_MEMBERS.items():
        if all(g in members for g in GT_GROUPS.get(gt, [gt])):
            return disp
    return gt


def correct_at_resolution(pred: str | None, gt: str) -> bool:
    return pred == gt or in_group(pred, gt)


def resolve_box_label(b: dict, merges: dict[str, str]) -> str:
    """Eval label for one box: taxon-node resolution when a vocab is loaded,
    otherwise the legacy string merge. Unresolvable -> 'outside vocabulary'."""
    if VOCAB is None:
        return merged(b["fine_label"], merges)
    lab, rel = VOCAB.resolve(lineage=b.get("lineage"), scientific=b.get("scientific_label"),
                             common=b.get("fine_label"))
    RELATION_COUNTS[rel] += 1
    if lab is None:
        return "outside vocabulary"
    if rel == "coarser":
        # Ancestor of one or more nodes. The model's finest name there (one
        # of its groups) is reported as that group; otherwise a roll-up: not
        # credited at top-1, scored by the hierarchical metric if it contains
        # the ground-truth node.
        rn = VOCAB.pred_rank_name(b.get("lineage"), b.get("scientific_label"))
        if rn in MODEL_GROUPS:
            return MODEL_GROUPS[rn]
        return f"{rn[0]}:{rn[1]} (coarser)" if rn else "outside vocabulary"
    return lab


def resolve_topk_entry(e: dict, merges: dict[str, str]) -> str:
    if VOCAB is None:
        return merged(e["common"], merges)
    lab, rel = VOCAB.resolve(lineage=e.get("lineage"), scientific=e.get("scientific"),
                             common=e.get("common"))
    if lab and rel == "coarser":
        rn = VOCAB.pred_rank_name(e.get("lineage"), e.get("scientific"))
        return MODEL_GROUPS.get(rn, "outside vocabulary")
    return lab if lab else "outside vocabulary"


def rollup_consistent(pred: str | None, gt: str) -> bool:
    """A coarser prediction whose taxon contains the ground-truth node."""
    if in_group(pred, gt):
        return True
    if VOCAB is None or not pred or not pred.endswith(" (coarser)"):
        return False
    rank, _, name = pred[:-len(" (coarser)")].partition(":")
    return all(VOCAB.is_ancestor(rank, name, g) for g in GT_GROUPS.get(gt, [gt]))


def gt_label(raw: str, merges: dict[str, str]) -> str:
    """The ground-truth class, mapped the way predictions are: to a vocabulary
    node when a vocab is loaded (directly, or through an alias), else through
    the string merges. Case, hyphens and blanks never make two classes."""
    raw = (raw or "").strip()
    low = " ".join(raw.lower().split())
    if low in NEGATIVE_LABELS or low in EXCLUDE_LABELS:
        return low
    if VOCAB is not None:
        lab = VOCAB.resolve_name(raw)
        if lab is not None:
            return lab
        if low in GT_GROUPS:
            members = GT_GROUPS[low]
            return members[0] if len(members) == 1 else low
        UNRESOLVED_GT[low] += 1
        return low
    return merges.get(raw, merges.get(low, low))


UNRESOLVED_GT: Counter = Counter()
GT_GROUPS: dict[str, list[str]] = {}     # reviewer word -> vocabulary labels it covers


def build_gt_groups(aliases: dict[str, list[str]]) -> dict[str, list[str]]:
    groups = {}
    for word, targets in aliases.items():
        labs: list[str] = []
        for t in targets:
            rank, sep, name = t.partition(":")
            if sep and rank in ("class", "order", "family", "genus", "species"):
                labs += VOCAB.labels_under(rank, name)
            elif VOCAB.resolve_name(t):
                labs.append(VOCAB.resolve_name(t))
        labs = list(dict.fromkeys(labs))
        if labs:
            groups[" ".join(word.lower().split())] = labs
    return groups


def credit_group(gt: str, label: str | None) -> str | None:
    """A prediction inside the ground truth's group is scored as the group:
    a member label, or a roll-up to a taxon all of whose labels are members
    ('genus:lepus (coarser)' for a reviewer's 'rabbit')."""
    group = GT_GROUPS.get(gt)
    if not label or not group or len(group) < 2:
        return label
    if label in group:
        return gt
    if label in GROUP_MEMBERS and set(GROUP_MEMBERS[label]) <= set(group):
        return gt         # the model's 'fox' group for a reviewer's 'fox'
    if label.endswith(" (coarser)"):
        rank, _, name = label[:-len(" (coarser)")].partition(":")
        under = VOCAB.labels_under(rank, name)
        if under and set(under) <= set(group):
            return gt
    return label


def usable_boxes(rec: dict, quality: str) -> list[dict]:
    """Boxes that may name the image: animal boxes the classifier labelled
    (not person / vehicle passthroughs, not 'skipped'), quality-filtered."""
    dets = [d for d in rec.get("detections") or []
            if d.get("det_label", "animal") == "animal" and d.get("label") not in ("", "skipped")]
    if quality == "all":
        return dets
    return [d for d in dets if d.get("quality", "ok") == "ok"]


def image_prediction(boxes: list[dict], agg: str, merges: dict[str, str],
                     top_k: int) -> tuple[str | None, float, list[str]]:
    """Return (top1_label, cls_score, topk_labels) for one image or sequence."""
    if not boxes:
        return None, 0.0, []
    if agg == "max_score":
        b = max(boxes, key=lambda d: d["det_score"])
        top1 = resolve_box_label(b, merges)
        # The ranked list starts with the record's own prediction. For an
        # ensemble (e.g. SpeciesNet roll-up) fine_label can differ from the
        # classifier's raw topk[0]; top-1 must score the final answer.
        topk: list[str] = [top1]
        for e in b.get("topk", []):
            m = resolve_topk_entry(e, merges)
            if m not in topk:
                topk.append(m)
        return top1, float(b["cls_score"]), topk[:top_k]
    if agg == "vote":
        score: dict[str, float] = defaultdict(float)
        for b in boxes:
            for e in b.get("topk", []):
                score[resolve_topk_entry(e, merges)] += b["det_score"] * e["score"]
        ranked = sorted(score.items(), key=lambda kv: -kv[1])
        top1, s = ranked[0]
        total = sum(score.values()) or 1.0
        return top1, s / total, [k for k, _ in ranked[:top_k]]
    raise ValueError(agg)


def hour_bucket(dt: str | None) -> str:
    if not dt:
        return "unknown"
    try:
        h = int(dt[11:13])
    except (ValueError, IndexError):
        return "unknown"
    return "day" if 7 <= h < 19 else "night"


# --------------------------------------------------------------------------
# evaluation
# --------------------------------------------------------------------------

def evaluate(items: list[dict], args, merges: dict[str, str]) -> dict:
    """items: [{key, gt, is_animal, boxes(all quality-filtered), location,
    hour, seq_id}] with boxes already filtered by quality."""
    out: dict = {}

    # ---- detection sweep
    det_rows = []
    for t in args.det_sweep:
        tp = fn = fp = tn = 0
        fp_by_type: Counter = Counter()
        n_by_type: Counter = Counter()
        fp_by_loc: Counter = Counter()
        n_by_loc: Counter = Counter()
        for it in items:
            # Presence/absence: any box counts, whatever its quality tag. A
            # truncated or low-pixel animal is still an animal in the frame.
            has = any(b["det_score"] >= t for b in it["all_boxes"]
                      if b.get("det_label", "animal") == "animal")
            if it["is_animal"]:
                tp += has
                fn += not has
            else:
                n_by_type[it["gt"]] += 1
                n_by_loc[it["location"]] += 1
                if has:
                    fp += 1
                    fp_by_type[it["gt"]] += 1
                    fp_by_loc[it["location"]] += 1
                else:
                    tn += 1
        p = tp / (tp + fp) if tp + fp else 0.0
        r = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * p * r / (p + r) if p + r else 0.0
        det_rows.append({
            "det_threshold": t, "tp": tp, "fn": fn, "fp": fp, "tn": tn,
            "precision": round(p, 4), "recall": round(r, 4), "f1": round(f1, 4),
            "fp_rate_by_negative_type": {
                k: round(fp_by_type[k] / n_by_type[k], 4) for k in sorted(n_by_type)},
            "fp_rate_by_location_top10": dict(sorted(
                ((k, round(fp_by_loc[k] / n_by_loc[k], 4)) for k in n_by_loc
                 if n_by_loc[k] >= 5), key=lambda kv: -kv[1])[:10]),
        })
    out["detection"] = det_rows
    best = max(det_rows, key=lambda r: r["f1"])
    log.info("detection: best F1 %.3f at det>=%.2f (P %.3f R %.3f)",
             best["f1"], best["det_threshold"], best["precision"], best["recall"])

    # ---- classification at fixed det threshold
    t = args.det_threshold
    cls_items = []
    for it in items:
        if not it["is_animal"]:
            continue
        boxes = [b for b in it["boxes"] if b["det_score"] >= t]
        if not boxes:
            continue
        top1, score, topk = image_prediction(boxes, args.agg, merges, max(args.top_ks))
        raw_pred = top1
        top1 = credit_group(it["gt"], top1)
        topk = list(dict.fromkeys(credit_group(it["gt"], k) for k in topk))
        cls_items.append({**it, "pred": top1, "raw_pred": raw_pred, "cls_score": score, "topk": topk,
                          "gt_res": model_label(it["gt"]),
                          "correct_res": correct_at_resolution(top1, it["gt"]),
                          "n_boxes": len(boxes),
                          "worst_quality": _worst_quality(it["all_boxes"], t)})
    n_animal = sum(it["is_animal"] for it in items)
    out["classification"] = {
        "det_threshold": t, "agg": args.agg,
        "animal_images": n_animal, "animal_images_with_detection": len(cls_items),
    }
    if not cls_items:
        log.warning("no animal images with detections at det>=%.2f", t)
        return out, [], {}, []

    topk_acc = {}
    for k in args.top_ks:
        hits = sum(it["gt"] in it["topk"][:k] for it in cls_items)
        topk_acc[f"top{k}"] = round(hits / len(cls_items), 4)
    out["classification"]["accuracy"] = topk_acc
    n = len(cls_items)
    grouped = [it for it in cls_items if it["pred"] in GROUP_MEMBERS]
    rolled = [it for it in cls_items if it["pred"] and it["pred"].endswith(" (coarser)")] + grouped
    consistent = sum(rollup_consistent(it["pred"], it["gt"]) for it in rolled)
    res_hits = sum(it["correct_res"] for it in cls_items)
    topk_acc["top1_at_model_resolution"] = round(res_hits / n, 4)
    out["classification"]["model_groups"] = dict(GROUP_MEMBERS)
    out["classification"]["hierarchical"] = {
        # correct at the node's rank, or a roll-up to an ancestor of the true node
        "top1_or_consistent_rollup": round((sum(it["gt"] == it["pred"] for it in cls_items)
                                            + consistent) / n, 4),
        # roll-ups include predictions of the model's groups; hedges are the rest
        "rollup_rate": round(len(rolled) / n, 4),
        "model_group_rate": round(len(grouped) / n, 4),
        "rollup_consistent_rate": round(consistent / len(rolled), 4) if rolled else None,
        "outside_vocabulary_rate": round(sum(it["pred"] == "outside vocabulary"
                                             for it in cls_items) / n, 4),
    }
    log.info("classification (%d imgs): %s", len(cls_items),
             ", ".join(f"{k} {v:.3f}" for k, v in topk_acc.items()))

    # accuracy vs coverage
    cov_rows = []
    for c in args.cls_sweep:
        kept = [it for it in cls_items if it["cls_score"] >= c]
        acc = (sum(it["gt"] == it["pred"] for it in kept) / len(kept)) if kept else 0.0
        cov_rows.append({"cls_min_conf": c, "coverage": round(len(kept) / len(cls_items), 4),
                         "top1_accuracy": round(acc, 4), "n": len(kept)})
    out["classification"]["accuracy_vs_coverage"] = cov_rows

    # per-class P/R and confusion, in the model's vocabulary: ground truth
    # its groups contain is a group row ('deer (genus Odocoileus)'), so a
    # model that can only say "deer" is scored on its diagonal
    classes = sorted({it["gt_res"] for it in cls_items} | {it["pred"] for it in cls_items})
    conf: dict[str, Counter] = {c: Counter() for c in classes}
    for it in cls_items:
        conf[it["gt_res"]][it["pred"]] += 1
    per_class = {}
    for c in classes:
        tp = conf[c][c]
        support = sum(conf[c].values())
        predicted = sum(conf[g][c] for g in classes)
        per_class[c] = {
            "support": support,
            "recall": round(tp / support, 4) if support else None,
            "precision": round(tp / predicted, 4) if predicted else None,
            "top_confusions": [k for k, _ in conf[c].most_common(4) if k != c][:3],
        }
    out["classification"]["per_class"] = per_class
    out["classification"]["confusion_classes"] = classes

    # splits
    def _split(keyfn):
        groups: dict[str, list] = defaultdict(list)
        for it in cls_items:
            groups[keyfn(it)].append(it["gt"] == it["pred"])
        return {k: {"n": len(v), "top1_accuracy": round(sum(v) / len(v), 4)}
                for k, v in sorted(groups.items())}
    out["classification"]["by_time_of_day"] = _split(lambda it: it["hour"])
    out["classification"]["by_worst_quality"] = _split(lambda it: it["worst_quality"])
    out["classification"]["by_n_boxes"] = _split(
        lambda it: "1" if it["n_boxes"] == 1 else ("2-3" if it["n_boxes"] <= 3 else "4+"))
    return out, cls_items, conf, classes


def _worst_quality(all_boxes: list[dict], t: float) -> str:
    order = ["ok", "truncated", "thin", "low_pixels", "skipped", "small", "edge"]
    qs = [b.get("quality", "ok") for b in all_boxes if b["det_score"] >= t]
    if not qs:
        return "none"
    return max(qs, key=lambda q: order.index(q) if q in order else len(order))


# --------------------------------------------------------------------------
# outputs
# --------------------------------------------------------------------------

ROLLED_UP, OTHER, OUTSIDE = "rolled up", "other", "outside vocabulary"


def _column(pred: str) -> str:
    return ROLLED_UP if pred and pred.endswith(" (coarser)") else (pred or OTHER)


def gt_order(conf: dict[str, Counter], cls_items: list[dict]) -> list[str]:
    """Ground-truth classes in the model's vocabulary, most frequent first."""
    support = Counter(it["gt_res"] for it in cls_items)
    return [c for c, _ in support.most_common()]


def display_matrix(conf: dict[str, Counter], rows: list[str], max_extra: int,
                   cols: list[str] | None = None) -> tuple[list[str], list[list[int]]]:
    """Rows: ground-truth classes. Columns: the same classes, then (unless
    `cols` fixes them) the `max_extra` most frequent other predictions, with
    every roll-up pooled as 'rolled up' and the remainder as 'other'."""
    row_set = set(rows)
    if cols is None:
        extra: Counter = Counter()
        for g in rows:
            for pred, n in conf.get(g, {}).items():
                if pred not in row_set:
                    extra[_column(pred)] += n
        keep = [c for c, _ in extra.most_common(max_extra)]
        cols = rows + keep + ([OTHER] if len(extra) > len(keep) and OTHER not in keep else [])
    col_set = set(cols)
    m = []
    for g in rows:
        r = Counter()
        for pred, n in conf.get(g, {}).items():
            c = pred if pred in row_set else _column(pred)
            r[c if c in col_set else OTHER] += n
        m.append([r[c] for c in cols])
    return cols, m


def _plot_matrix(ax, rows, cols, m, title=None):
    import numpy as np
    a = np.array(m, dtype=float)
    row = a.sum(axis=1, keepdims=True)
    norm = np.divide(a, row, out=np.zeros_like(a), where=row > 0)
    ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(cols)), cols, rotation=90, fontsize=7)
    ax.set_yticks(range(len(rows)), [f"{r} ({int(row[i, 0])})" for i, r in enumerate(rows)], fontsize=7)
    ax.set_xlabel("predicted"); ax.set_ylabel("ground truth (n)")
    # the boundary between ground-truth classes and other predictions
    ax.axvline(len(rows) - 0.5, color="0.5", lw=0.8)
    for i in range(len(rows)):
        for j in range(len(cols)):
            if a[i, j]:
                ax.text(j, i, int(a[i, j]), ha="center", va="center", fontsize=6,
                        color="white" if norm[i, j] > 0.5 else "black")
    if title:
        ax.set_title(title, fontsize=9)


def write_confusion(conf, classes, cls_items, out_dir: Path, max_extra: int) -> None:
    # every label, unpooled, for anyone who needs the raw counts
    with open(out_dir / "confusion_matrix_full.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["gt \\ pred"] + classes)
        for g in classes:
            w.writerow([g] + [conf[g][p] for p in classes])
    rows = gt_order(conf, cls_items)
    cols, m = display_matrix(conf, rows, max_extra)
    with open(out_dir / "confusion_matrix.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["gt \\ pred"] + cols)
        for g, r in zip(rows, m):
            w.writerow([g] + r)
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(max(6, 0.45 * len(cols)), max(5, 0.45 * len(rows))))
        _plot_matrix(ax, rows, cols, m, out_dir.name)
        fig.tight_layout()
        fig.savefig(out_dir / "confusion_matrix.png", dpi=150)
        plt.close(fig)
    except Exception as e:  # noqa: BLE001
        log.warning("confusion_matrix.png not written: %s", e)


def write_comparison(results: dict[str, dict], out_dir: Path, max_extra: int = 8) -> None:
    """One row per model, one wide per-image table, and every model's
    confusion matrix (in its own vocabulary) in one figure."""
    with open(out_dir / "comparison.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["model", "n", "top1", "hier", "rollup", "outside", "top3",
                    "det_best_f1", "det_best_threshold", "top1_at_model_resolution",
                    "model_groups"])
        log.info("\n%-48s %5s %6s %6s %7s %8s %6s %7s", "model", "n", "top1", "hier",
                 "rollup", "outside", "top3", "top1@res")
        for name, r in results.items():
            c = r["metrics"].get("classification", {})
            acc, h = c.get("accuracy", {}), c.get("hierarchical", {})
            best = max(r["metrics"]["detection"], key=lambda x: x["f1"])
            row = [name, c.get("animal_images_with_detection", 0), acc.get("top1"),
                   h.get("top1_or_consistent_rollup"), h.get("rollup_rate"),
                   h.get("outside_vocabulary_rate"), acc.get("top3"),
                   best["f1"], best["det_threshold"], acc.get("top1_at_model_resolution"),
                   "; ".join(f"{g} = {' + '.join(m)}" for g, m in r.get("groups", {}).items())]
            w.writerow(row)
            log.info("%-48s %5d %6.3f %6.3f %7.3f %8.3f %6.3f %7.3f", name, row[1],
                     *[x or 0.0 for x in row[2:7]], row[9] or 0.0)

    keys = list(dict.fromkeys(k for r in results.values() for k in r["by_key"]))
    with open(out_dir / "per_image_by_model.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["key", "gt"] + [f"{n}:{x}" for n in results for x in ("pred", "cls_score")]
                   + ["n_models_correct", "n_models_correct_at_resolution"])
        for k in keys:
            its = [r["by_key"].get(k) for r in results.values()]
            gt = next(it["gt"] for it in its if it)
            w.writerow([k, gt] + [v for it in its for v in
                                  ((it["pred"], round(it["cls_score"], 4)) if it else ("", ""))]
                       + [sum(1 for it in its if it and it["pred"] == it["gt"]),
                          sum(1 for it in its if it and it["correct_res"])])

    scored = {n: r for n, r in results.items() if r["conf"]}
    if not scored:
        return
    # Each panel is in its model's own vocabulary (a model that can only say
    # "deer" gets one 'deer (genus Odocoileus)' row for mule + white-tailed
    # deer). Rows keep one order across panels: overall ground-truth support,
    # a group row taking the place of its most frequent member.
    support: Counter = Counter()
    for r in scored.values():
        for it in r["cls_items"]:
            support[it["gt"]] += 1
    order = [c for c, _ in support.most_common()]
    panels = []
    for name, r in scored.items():
        to_res = {it["gt"]: it["gt_res"] for it in r["cls_items"]}
        rows = list(dict.fromkeys(to_res[g] for g in order if g in to_res))
        cols, m = display_matrix(r["conf"], rows, max_extra)
        acc = r["metrics"]["classification"]["accuracy"]
        title = f"{name}\ntop-1 {acc.get('top1', 0):.3f}"
        if r.get("groups"):
            title += f" · at model resolution {acc.get('top1_at_model_resolution', 0):.3f}"
        panels.append((rows, cols, m, title))
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        k = len(panels)
        ncol = min(3, k)
        nrow = -(-k // ncol)
        side = max(5, 0.4 * max(len(c) for _, c, _, _ in panels))
        fig, axes = plt.subplots(nrow, ncol, figsize=(side * ncol, side * nrow), squeeze=False)
        for ax, (rows, cols, m, title) in zip(axes.flat, panels):
            _plot_matrix(ax, rows, cols, m, title)
        for ax in list(axes.flat)[k:]:
            ax.axis("off")
        fig.tight_layout()
        fig.savefig(out_dir / "confusion_matrices.png", dpi=130)
        plt.close(fig)
    except Exception as e:  # noqa: BLE001
        log.warning("confusion_matrices.png not written: %s", e)


def write_per_image(items: list[dict], cls_by_key: dict[str, dict], t: float,
                    out_dir: Path) -> None:
    with open(out_dir / "per_image.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["key", "seq_id", "location", "hour", "gt", "is_animal",
                    "n_boxes_at_t", "max_det_score", "n_boxes_any_quality", "pred", "cls_score",
                    "topk", "correct", "pred_label", "correct_at_resolution"])
        for it in items:
            boxes = [b for b in it["boxes"] if b["det_score"] >= t]
            c = cls_by_key.get(it["key"])
            w.writerow([
                it["key"], it["seq_id"], it["location"], it["hour"], it["gt"],
                int(it["is_animal"]), len(boxes),
                round(max((b["det_score"] for b in it["all_boxes"]), default=0.0), 4),
                sum(b["det_score"] >= t for b in it["all_boxes"]),
                c["pred"] if c else "", round(c["cls_score"], 4) if c else "",
                "|".join(c["topk"]) if c else "",
                int(c["gt"] == c["pred"]) if c else "",
                c["raw_pred"] if c else "",
                int(c["correct_res"]) if c else "",
            ])


# --------------------------------------------------------------------------
# main
# --------------------------------------------------------------------------

def build_items(labels: list[dict], preds: dict[str, dict], merges: dict[str, str],
                quality: str, sequence_level: bool,
                unlabelled: str = "skip") -> tuple[list[dict], int, int]:
    items, missing, n_unlabelled = [], 0, 0
    n_excluded = Counter()
    for im in labels:
        key = _key(im["file_name"])
        rec = preds.get(key)
        if rec is None:
            missing += 1
            continue
        if im.get("labels"):
            gt_raw = im["labels"][0]
        elif unlabelled == "skip":
            n_unlabelled += 1
            continue
        else:
            gt_raw = "empty"
        gt = gt_label(gt_raw, merges)
        if gt in EXCLUDE_LABELS:
            n_excluded[gt] += 1
            continue
        items.append({
            "key": key, "seq_id": im.get("seq_id", key), "location": im.get("location", "?"),
            "hour": hour_bucket(im.get("datetime")),
            "gt": gt, "is_animal": gt not in NEGATIVE_LABELS,
            "boxes": usable_boxes(rec, quality),
            "all_boxes": rec.get("detections") or [],
        })
    if n_excluded:
        log.info("left out, reviewer unsure: %s", dict(n_excluded))
    if not sequence_level:
        return items, missing, n_unlabelled
    groups: dict[str, list[dict]] = defaultdict(list)
    for it in items:
        groups[it["seq_id"]].append(it)
    seq_items = []
    for seq, frames in groups.items():
        f0 = frames[0]
        seq_items.append({
            **f0, "key": seq,
            "boxes": [b for f in frames for b in f["boxes"]],
            "all_boxes": [b for f in frames for b in f["all_boxes"]],
        })
    return seq_items, missing, n_unlabelled


def add_arguments(ap: argparse.ArgumentParser) -> None:
    ap.add_argument("--labels", required=True)
    ap.add_argument("--pred", required=True,
                    help="a run folder, or a folder of run folders (deploy output/ or "
                         "output/<camera>/): every model is scored separately")
    ap.add_argument("--out", default=None, help="default: <pred>/eval")
    ap.add_argument("--depth", type=int, default=3,
                    help="how far below --pred to look for run folders (default 3)")
    ap.add_argument("--det-threshold", type=float, default=0.50,
                    help="det_score floor for the classification section")
    ap.add_argument("--det-sweep", default=",".join(map(str, DEFAULT_DET_SWEEP)))
    ap.add_argument("--cls-sweep", default=",".join(map(str, DEFAULT_CLS_SWEEP)))
    ap.add_argument("--agg", choices=["max_score", "vote"], default="max_score")
    ap.add_argument("--quality", choices=["ok", "all"], default="ok")
    ap.add_argument("--top-ks", default="1,3,5")
    ap.add_argument("--sequence-level", action="store_true")
    ap.add_argument("--no-merge", action="store_true")
    ap.add_argument("--vocab", default=None,
                    help="taxon-node vocabulary CSV (taxonomy/idaho_vocab.csv); predictions "
                         "and ground truth resolve to its nodes instead of string merges")
    ap.add_argument("--gt-aliases", default=None, metavar="JSON",
                    help='{"reviewer word": ["vocab label" | "rank:taxon", ...]} added to the '
                         'built-in aliases (sheep, cattle, dog, rabbit, bird, ...); several '
                         'labels make a group in which any member counts as correct')
    ap.add_argument("--unlabelled", choices=["skip", "empty"], default="skip",
                    help="images whose labels list is empty: skip them (default; unreviewed "
                         "ingest output) or score them as empty")
    ap.add_argument("--cm-extra", type=int, default=8,
                    help="non-ground-truth prediction columns kept in confusion_matrix.csv/.png "
                         "before the rest are pooled as 'other' (default 8)")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    add_arguments(ap)
    return run(ap.parse_args(argv))


def evaluate_model(name: str, dirs: list[Path], labels: list[dict], args, merges,
                   out_dir: Path) -> dict:
    """Score one model (its run folders pooled) into out_dir."""
    out_dir.mkdir(parents=True, exist_ok=True)
    fh = logging.FileHandler(out_dir / "eval.log", mode="w")
    logging.getLogger().addHandler(fh)
    try:
        RELATION_COUNTS.clear()
        UNRESOLVED_GT.clear()
        log.info("===== %s =====", name)
        for d in dirs:
            log.info("run folder: %s", d)
        preds = load_predictions(dirs)
        groups = set_model_groups(dirs, preds)
        items, missing, n_unl = build_items(labels, preds, merges, args.quality,
                                            args.sequence_level, args.unlabelled)
        unit = "sequences" if args.sequence_level else "images"
        log.info("%d labelled images, %d without predictions, %d unlabelled (skipped), "
                 "%d %s evaluated", len(labels), missing, n_unl, len(items), unit)
        log.info("gt distribution: %s", dict(Counter(it["gt"] for it in items).most_common()))
        blind = sorted({it["gt"] for it in items if it["is_animal"]} & set(UNNAMEABLE))
        if blind:
            log.warning("this model has no class for ground-truth node(s) %s: every one of "
                        "those images is scored wrong (a binomial mismatch with the "
                        "vocabulary, or the model really lacks them)", blind)
        if UNRESOLVED_GT:
            log.warning("ground-truth labels not in the vocabulary (kept as written, every "
                        "prediction for them counts as wrong): %s", dict(UNRESOLVED_GT))
        metrics, cls_items, conf, classes = evaluate(items, args, merges)
        metrics["config"] = {k: v for k, v in vars(args).items() if not callable(v)}
        metrics["model"] = name
        metrics["model_resolution"] = {"groups": groups, "ground_truth_without_a_class": blind}
        metrics["run_folders"] = [str(d) for d in dirs]
        if VOCAB is not None:
            metrics["vocab_resolution"] = dict(RELATION_COUNTS)
            metrics["gt_outside_vocabulary"] = dict(UNRESOLVED_GT)
            log.info("prediction relation to vocabulary nodes: %s", dict(RELATION_COUNTS))
        metrics["n_labelled"] = len(labels)
        metrics["n_missing_predictions"] = missing
        metrics["n_unlabelled_skipped"] = n_unl
        metrics["unit"] = unit
        (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))
        write_per_image(items, {c["key"]: c for c in cls_items}, args.det_threshold, out_dir)
        if conf:
            write_confusion(conf, classes, cls_items, out_dir, args.cm_extra)
        log.info("wrote %s", out_dir)
        return {"metrics": metrics, "cls_items": cls_items, "conf": conf, "groups": groups,
                "by_key": {c["key"]: c for c in cls_items}}
    finally:
        logging.getLogger().removeHandler(fh)
        fh.close()


def run(args: argparse.Namespace) -> int:
    args.det_sweep = [float(x) for x in args.det_sweep.split(",")]
    args.cls_sweep = [float(x) for x in args.cls_sweep.split(",")]
    args.top_ks = [int(x) for x in args.top_ks.split(",")]

    pred_dir = Path(args.pred)
    out_dir = Path(args.out) if args.out else pred_dir / "eval"
    out_dir.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(message)s",
                        handlers=[logging.StreamHandler(sys.stdout)])
    merges = {} if args.no_merge else IDAHO_EVAL_MERGES
    global VOCAB
    if args.vocab:
        VOCAB = Vocab.load(args.vocab)
        log.info("vocabulary: %s (%d labels, %d member taxa)", args.vocab,
                 len(VOCAB.labels), len(VOCAB.members))
        aliases = dict(DEFAULT_GT_ALIASES)
        if args.gt_aliases:
            aliases.update(json.loads(Path(args.gt_aliases).read_text()))
        GT_GROUPS.clear()
        GT_GROUPS.update(build_gt_groups(aliases))
        log.info("ground-truth aliases: %s", "; ".join(
            f"{w} -> {', '.join(l) if len(l) < 6 else f'{len(l)} labels'}" for w, l in GT_GROUPS.items()))

    labels = load_labels(Path(args.labels))
    n_labelled = sum(1 for im in labels if im.get("labels"))
    if not n_labelled and args.unlabelled == "skip":
        log.error("%s: none of its %d images has a label (an unreviewed `wytrap ingest` "
                  "template?). Fill in 'labels' from a review first, or pass a reviewed "
                  "labels file; there is nothing to score.", args.labels, len(labels))
        return 2
    log.info("%d of %d images in %s carry a label", n_labelled, len(labels), args.labels)
    runs = find_runs(pred_dir, args.depth)
    # Labels and predictions must describe the same images (an October
    # labels file against a December output matches nothing).
    sample_runs = runs[:1] or [pred_dir]
    probe = load_predictions(sample_runs) if runs else {}
    if runs and not any(_key(im["file_name"]) in probe for im in labels):
        others = [d for d in runs if d.name == runs[0].name]
        probe = load_predictions(others)
        if not any(_key(im["file_name"]) in probe for im in labels):
            log.error("no image in %s has a prediction under %s: are they the same data set? "
                      "labels name e.g. %s; predictions name e.g. %s", args.labels, pred_dir,
                      [_key(im["file_name"]) for im in labels[:2]], list(probe)[:2])
            return 2
    if not runs or runs == [pred_dir]:
        # one run (or per-image JSONs only): the original single-model layout
        evaluate_model(pred_dir.name, [pred_dir], labels, args, merges, out_dir)
        return 0

    groups = group_runs(runs)
    log.info("%d run folders under %s -> %d models: %s", len(runs), pred_dir, len(groups),
             ", ".join(f"{n} ({len(d)})" for n, d in groups.items()))
    results = {name: evaluate_model(name, dirs, labels, args, merges, out_dir / name)
               for name, dirs in groups.items()}
    write_comparison(results, out_dir, args.cm_extra)
    log.info("wrote %s/comparison.csv, per_image_by_model.csv, confusion_matrices.png", out_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
