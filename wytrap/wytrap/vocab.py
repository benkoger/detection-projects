"""Taxon-node evaluation vocabulary and resolver.

A vocabulary (taxonomy/*.csv) is a list of labelled taxon nodes. Each row is
one member taxon of a label, given by its GBIF-backbone lineage; the node's
rank is the deepest filled rank. A prediction resolves to a label when its
lineage matches a member at that member's rank (and agrees on the ranks
above it). The resolver reports the relation between prediction and node:

    exact    prediction is at the node's rank            (mule deer -> deer? no: finer)
    finer    prediction is a descendant of the node      (mule deer -> deer)
    coarser  prediction is an ancestor of the node       (Cervidae -> deer)
    none     prediction lies outside every node

Predictions reach the resolver either as a lineage dict (SpeciesNet labels,
AddaxAI taxonomy.csv rows) or as a scientific binomial (BioCLIP prompts),
which is looked up in the nodes' prompt tables first and then by genus.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass, field
from pathlib import Path

RANKS = ("class", "order", "family", "genus", "species")


@dataclass
class Member:
    label: str
    lineage: dict[str, str]           # rank -> canonical name (lower-cased)
    rank: str                         # deepest filled rank
    prompts: list[tuple[str, str]] = field(default_factory=list)  # (binomial, common)
    synonyms: list[str] = field(default_factory=list)  # other names models use (lower-cased)


@dataclass
class Vocab:
    members: list[Member]
    labels: list[str]
    binomial_index: dict[str, Member]  # lower-cased binomial (prompt or synonym) -> member
    genus_alias: dict[str, str] = field(default_factory=dict)  # synonym genus -> vocab genus

    @classmethod
    def load(cls, path: str | Path) -> "Vocab":
        members: list[Member] = []
        with open(path, newline="", encoding="utf-8") as f:
            rows = [r for r in csv.DictReader(l for l in f if not l.startswith("#"))]
        for r in rows:
            lin = {k: (r.get(k) or "").strip().lower() for k in RANKS}
            if lin["species"] and lin["genus"]:
                lin["species"] = f"{lin['genus']} {lin['species']}"  # store binomial
            rank = next(k for k in reversed(RANKS) if lin[k])
            prompts = []
            for p in (r.get("prompts") or "").split(";"):
                p = p.strip()
                if not p:
                    continue
                sci, _, com = p.partition("|")
                prompts.append((sci.strip(), (com or sci).strip()))
            # Names other taxonomies use for this taxon (a renamed genus, a
            # different epithet spelling, a regional stand-in species). They
            # only match model labels; unlike prompts, BioCLIP never sees them.
            syn = [" ".join(x.lower().split()) for x in (r.get("synonyms") or "").split(";")
                   if x.strip()]
            members.append(Member(r["label"].strip(), lin, rank, prompts, syn))
        labels = list(dict.fromkeys(m.label for m in members))
        idx = {sci.lower(): m for m in members for sci, _ in m.prompts}
        idx.update({x: m for m in members for x in m.synonyms if " " in x})
        # A synonym's genus stands for the member's genus wherever a model uses
        # it without a species (AddaxAI's genus-only "chipmunk" = Neotamias),
        # unless it is a genus of the vocabulary itself or names two genera.
        genera = {m.lineage["genus"] for m in members if m.lineage["genus"]}
        alias: dict[str, set[str]] = {}
        for m in members:
            for x in m.synonyms:
                g = x.split()[0]
                if m.lineage["genus"] and g != m.lineage["genus"] and g not in genera:
                    alias.setdefault(g, set()).add(m.lineage["genus"])
        genus_alias = {g: next(iter(t)) for g, t in alias.items() if len(t) == 1}
        return cls(members, labels, idx, genus_alias)

    def norm_lineage(self, lin: dict | None) -> dict[str, str]:
        """Lower-cased ranks, species as a full binomial ('aegagrus hircus' under
        genus capra -> 'capra aegagrus hircus'), and a synonym genus replaced by
        the vocabulary's unless the whole binomial is itself a known name."""
        n = {k: ((lin or {}).get(k) or "").strip().lower() for k in RANKS}
        g = n["genus"]
        if g and n["species"].startswith(g[0] + ". "):     # SpeciesNet 'u. arctos' (grizzly)
            n["species"] = n["species"][3:]
        if n["species"] and g and not n["species"].startswith(g + " "):
            n["species"] = f"{g} {n['species']}"
        if n["species"] in self.binomial_index:
            return n
        a = self.genus_alias.get(g)
        if a:
            n["genus"] = a
            if n["species"]:
                n["species"] = a + n["species"][len(g):]
        return n

    # ---- resolution -------------------------------------------------------
    def resolve_lineage(self, lin: dict[str, str]) -> tuple[str | None, str]:
        """Return (label, relation) for a lineage dict (any ranks may be missing)."""
        lin = self.norm_lineage(lin)
        pred_rank = next((k for k in reversed(RANKS) if lin[k]), None)
        if pred_rank is None:
            return None, "none"
        # A species we list as a prompt resolves directly, even when the
        # lineage lacks the node's rank (e.g. no 'order' for a lagomorph).
        if lin["species"] in self.binomial_index:
            m = self.binomial_index[lin["species"]]
            return m.label, ("exact" if m.rank == "species" else "finer")
        best: tuple[str | None, str] = (None, "none")
        for m in self.members:
            node_rank = m.rank
            # finer or exact: prediction has the node's rank filled and it matches
            if lin[node_rank] and lin[node_rank] == m.lineage[node_rank] and \
                    all(not lin[k] or not m.lineage[k] or lin[k] == m.lineage[k]
                        for k in RANKS[:RANKS.index(node_rank)]):
                rel = "exact" if pred_rank == node_rank else "finer"
                return m.label, rel
            # coarser: prediction rank is above the node and the node sits under it
            if RANKS.index(pred_rank) < RANKS.index(node_rank) and \
                    m.lineage[pred_rank] == lin[pred_rank] and best[0] is None:
                best = (m.label, "coarser")
        return best

    def resolve_binomial(self, sci: str) -> tuple[str | None, str]:
        """Resolve a scientific name (binomial or genus) via prompt tables, then genus."""
        s = (sci or "").strip().lower()
        if not s:
            return None, "none"
        if s in self.binomial_index:
            m = self.binomial_index[s]
            return m.label, ("exact" if m.rank == "species" else "finer")
        parts = s.split()
        lin = {"genus": parts[0]}
        if len(parts) >= 2:
            lin["species"] = s
        return self.resolve_lineage(lin)

    def resolve(self, lineage: dict | None = None, scientific: str | None = None,
                common: str | None = None) -> tuple[str | None, str]:
        """Try lineage, then scientific name, then a common name equal to a label."""
        if lineage:
            lab, rel = self.resolve_lineage(lineage)
            if lab:
                return lab, rel
        if scientific:
            lab, rel = self.resolve_binomial(scientific)
            if lab:
                return lab, rel
        c = (common or "").strip().lower()
        if c in self.labels:
            return c, "exact"
        return None, "none"

    def resolve_name(self, name: str) -> str | None:
        """A ground-truth label written by a person (vocabulary label, prompt
        common name, binomial or genus, any case) -> vocabulary label."""
        def norm(x: str) -> str:            # "white tailed deer" == "White-tailed deer"
            return " ".join((x or "").lower().replace("-", " ").split())
        n = norm(name)
        if not n:
            return None
        for m in self.members:
            if norm(m.label) == n or any(norm(com) == n for _, com in m.prompts):
                return m.label
        lab, rel = self.resolve_binomial(n)
        return lab if lab and rel != "coarser" else None

    def labels_under(self, rank: str, name: str) -> list[str]:
        """Labels whose every member lies inside taxon (rank, name), e.g.
        ('family', 'leporidae') -> every rabbit and hare label."""
        name = name.strip().lower()
        out = []
        for lab in self.labels:
            ms = [m for m in self.members if m.label == lab]
            if ms and all(m.lineage.get(rank) == name for m in ms):
                out.append(lab)
        return out

    def pred_rank_name(self, lineage: dict | None, scientific: str | None = None) -> tuple[str, str] | None:
        """Deepest (rank, name) of a prediction, for ancestor checks."""
        raw = dict(lineage or {})
        if not any((raw.get(k) or "").strip() for k in RANKS) and scientific:
            parts = scientific.strip().lower().split()
            if parts:
                raw = {"genus": parts[0], "species": " ".join(parts[1:])}
        lin = self.norm_lineage(raw)
        for k in reversed(RANKS):
            if lin[k]:
                return k, lin[k]
        return None

    def is_ancestor(self, rank: str, name: str, label: str) -> bool:
        """True if taxon (rank, name) contains every member of `label`'s node."""
        ms = [m for m in self.members if m.label == label]
        return bool(ms) and all(m.lineage.get(rank) == name for m in ms) and \
            all(RANKS.index(rank) <= RANKS.index(m.rank) for m in ms)

    # ---- candidate lists for masking ---------------------------------------
    def bioclip_species_lines(self) -> list[str]:
        seen, out = set(), []
        for m in self.members:
            for sci, com in m.prompts:
                if sci not in seen:
                    seen.add(sci)
                    out.append(f"{sci} | {com}")
        return out

    def allowed(self, lineage: dict) -> bool:
        lab, rel = self.resolve_lineage(lineage)
        return lab is not None and rel in ("exact", "finer")

    def candidate_classes(self, lineages: dict[str, dict]) -> set[str]:
        """The subset of a model's classes that forms the shared candidate set.

        Applied identically to every model so all face the same decision:
          * a species-level class is kept if its binomial is a listed regional
            species (a vocabulary prompt); otherwise only if the model has no
            listed species for that node at all, so a coarse regional model's
            stand-in class (e.g. one cottontail for all rabbits) is not lost;
          * a class at the node's own rank or above it within the node is kept
            ("odocoileus species", "sciuridae family");
          * a class between the node and species level (a genus under a family
            node) is kept only if it contains a listed species, so
            "tamiasciurus species" stays and African squirrel genera go.
        """
        listed_genera = {b.split()[0] for b in self.binomial_index}
        info = {}
        for code, lin in lineages.items():
            n = self.norm_lineage(lin)
            lab, rel = self.resolve_lineage(n)
            if lab is None or rel not in ("exact", "finer"):
                continue
            info[code] = (n, lab, rel)
        has_listed = {lab for n, lab, _ in info.values() if n["species"] in self.binomial_index}
        # A class coarser than the nodes it spans ("Odocoileus spp." against
        # mule deer + white-tailed deer nodes) is the model's only way to name
        # them when it has no finer class for any of them: keep it, or every
        # deer is forced onto elk or coyote. See resolution_groups().
        groups = self.resolution_groups(lineages)
        keep = {code for code, lin in lineages.items()
                if code not in info and self.pred_rank_name(lin) in groups}
        for code, (n, lab, rel) in info.items():
            if n["species"]:
                if n["species"] in self.binomial_index or lab not in has_listed:
                    keep.add(code)
            elif rel == "exact":
                keep.add(code)
            elif n["genus"] and n["genus"] in listed_genera:
                keep.add(code)
        return keep

    def resolution_groups(self, lineages: dict[str, dict]) -> dict[tuple[str, str], list[str]]:
        """The model's coarse classes that are its finest name for some nodes.

        `lineages` is the model's class code -> lineage. A class above the
        nodes' rank (genus Odocoileus over the mule deer and white-tailed deer
        nodes) is the finest the model can say for every node under it that it
        has no finer class for: a group at the model's resolution, not a hedge.
        Finer groups claim their nodes first, so AddaxAI's "squirrel" (family
        Sciuridae) covers the ground squirrels and marmot but not the
        chipmunks its genus-level "chipmunk" class already names.
        Returns (rank, taxon) -> the vocabulary labels it is the finest name
        for, e.g. {("genus", "odocoileus"): ["mule deer", "white-tailed deer"]}.
        A coarse class whose nodes all have finer classes (SpeciesNet's
        "odocoileus species" beside "mule deer") is a roll-up, not returned.
        """
        named: set[str] = set()
        coarse: set[tuple[str, str]] = set()
        for lin in lineages.values():
            lab, rel = self.resolve_lineage(lin)
            if lab is not None and rel in ("exact", "finer"):
                named.add(lab)
            elif rel == "coarser":
                rn = self.pred_rank_name(lin)
                if rn:
                    coarse.add(rn)
        return self.groups_for(named, coarse)

    def groups_for(self, named: set[str], coarse: set[tuple[str, str]]) -> dict[tuple[str, str], list[str]]:
        """Given the nodes a model names directly and the coarse taxa it has,
        each coarse taxon's group: the nodes under it nothing finer names."""
        out: dict[tuple[str, str], list[str]] = {}
        claimed = set(named)
        for rn in sorted(coarse, key=lambda t: (-RANKS.index(t[0]), t[1])):   # finest first
            free = [lab for lab in self.labels_under(*rn) if lab not in claimed]
            if free:
                out[rn] = free
                claimed |= set(free)
        return out

    def species(self) -> list[dict]:
        """The prompts as wytrap Species dicts (the BioCLIP candidate set)."""
        seen, out = set(), []
        for m in self.members:
            for sci, com in m.prompts:
                if sci not in seen:
                    seen.add(sci)
                    out.append({"scientific": sci, "common": com})
        return out


# ---- `wytrap vocab`: write the per-model candidate lists ---------------------

def write_lists(vocab_path: str | Path, speciesnet_model: str | None = None,
                zoo: list[str] | None = None, log=print) -> dict:
    """Write <vocab>.bioclip.txt and, with a SpeciesNet model, <vocab>.speciesnet.txt;
    report which classes of each AddaxAI zoo model fall inside the vocabulary.
    The classifiers derive the same sets at load time; the files are for
    inspection and for tools that want a plain list."""
    from wytrap.taxonomy import speciesnet_lineage

    vpath = Path(vocab_path)
    v = Vocab.load(vpath)
    lines = v.bioclip_species_lines()
    out = vpath.with_suffix(".bioclip.txt")
    out.write_text("# generated from %s: one prompt per vocabulary member species\n" % vpath.name
                   + "\n".join(lines) + "\n")
    log(f"[vocab] {len(v.labels)} labels, {len(v.members)} member taxa, "
        f"{len(lines)} BioCLIP prompts -> {out}")
    report = {"labels": v.labels, "bioclip_prompts": len(lines)}

    if speciesnet_model:
        from speciesnet.utils import ModelInfo
        with open(ModelInfo(speciesnet_model).classifier_labels, encoding="utf-8") as f:
            all_labels = [l.strip() for l in f if l.strip()]
        cand = v.candidate_classes({lab: speciesnet_lineage(lab) for lab in all_labels})
        keep = [lab for lab in all_labels if lab in cand]
        out = vpath.with_suffix(".speciesnet.txt")
        out.write_text("\n".join(keep) + "\n")
        by_label: dict[str, int] = {}
        for lab in keep:
            n, _ = v.resolve_lineage(speciesnet_lineage(lab))
            by_label[n] = by_label.get(n, 0) + 1
        log(f"[vocab] SpeciesNet targets: {len(keep)} of {len(all_labels)} labels -> {out}")
        log(f"        per node: {by_label}")
        missing = [l for l in v.labels if l not in by_label]
        if missing:
            log(f"        nodes with no SpeciesNet label: {missing}")
        report["speciesnet"] = {"kept": len(keep), "per_node": by_label, "missing": missing}

    for repo in zoo or []:
        from wytrap.classifiers.addax import load_label_map, load_model_dir
        _, lins = load_label_map(load_model_dir(repo))
        cand = v.candidate_classes(lins)
        allowed = sorted(c for c in lins if c in cand)
        dropped = sorted(c for c in lins if c not in cand)
        log(f"[vocab] {repo}: {len(allowed)} classes inside vocabulary, {len(dropped)} masked")
        log(f"        kept: {allowed}")
        log(f"        masked: {dropped}")
        report[repo] = {"kept": allowed, "masked": dropped}
    return report
