#!/usr/bin/env python
"""C2 step 03 - design-stage diagnostics computed BEFORE the protocol is frozen.
Uses only gene identifiers, embedding vocabularies and the CORUM table (no expression responses, no model fitting):
 - perturbed-gene coverage of every embedding per dataset
 - duplicated read-out gene symbols
 - CORUM co-complex connected-component structure of the perturbed genes
 - shared perturbed / read-out genes between K562 and RPE1
"""
import json, csv, collections, os
import numpy as np

C = "/path/to/cellcleanroom_work/work/revision/C2_perturbation"
emb = {k: set(np.load(f"{C}/data/embeddings/{k}.npz")["genes"].tolist()) for k in ["scgpt_cp", "geneformer_v1_10m", "uce_esm2_input"]}
sym2ens_gf = json.load(open(f"{C}/data/embeddings/geneformer_gc30M_symbol_to_ensembl.json"))

# CORUM: complex -> set of gene symbols
complexes = []
for r in csv.DictReader(open(f"{C}/data/groups/corum_humanComplexes.txt", encoding="utf-8"), delimiter="\t"):
    g = {x.strip() for x in r["subunits_gene_name"].split(";") if x.strip() and x.strip() != "None"}
    complexes.append((r["complex_id"], r["complex_name"], g))

def components(genes, max_complex_size=None):
    genes = sorted(genes); gs = set(genes)
    parent = {g: g for g in genes}
    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]; x = parent[x]
        return x
    n_used = 0
    for cid, cname, mem in complexes:
        if max_complex_size is not None and len(mem) > max_complex_size:
            continue
        m = sorted(mem & gs)
        if len(m) >= 2:
            n_used += 1
            for x in m[1:]:
                ra, rb = find(m[0]), find(x)
                if ra != rb:
                    parent[max(ra, rb)] = min(ra, rb)
    comp = collections.defaultdict(list)
    for g in genes:
        comp[find(g)].append(g)
    sizes = sorted((len(v) for v in comp.values()), reverse=True)
    in_any = sum(1 for g in genes if any(g in mem for _, _, mem in complexes))
    return {"n_genes": len(genes), "n_genes_in_any_corum_complex": in_any, "n_complexes_linking": n_used,
            "n_groups": len(comp), "n_singletons": sum(s == 1 for s in sizes), "largest_sizes": sizes[:12],
            "largest_fraction": sizes[0] / len(genes)}

out = {"corum_n_complexes": len(complexes), "corum_complex_size_quantiles": np.quantile([len(m) for _, _, m in complexes], [0.5, 0.9, 0.99, 1]).tolist()}
D = {}
for name in ["replogle_k562_essential", "replogle_rpe1_essential", "norman"]:
    z = np.load(f"{C}/data/pseudobulk/{name}.npz")
    conds = [c for c in z["conditions"].tolist() if c != "ctrl"]
    pert_genes = sorted({g for c in conds for g in c.split("+")})
    sym = z["gene_symbol"].tolist(); gid = z["gene_id"].tolist()
    cnt = collections.Counter(sym)
    dup = sorted(s for s, c in cnt.items() if c > 1)
    sym2id = {}
    for s, i in zip(sym, gid):
        sym2id.setdefault(s, i)
    def gf_cov(g):
        e = sym2id.get(g)
        if e is not None and e in emb["geneformer_v1_10m"]:
            return "dataset_var_id"
        e = sym2ens_gf.get(g)
        if e is not None and e in emb["geneformer_v1_10m"]:
            return "gc30M_name_dict"
        return None
    cov = {
        "scgpt_cp": [g in emb["scgpt_cp"] for g in pert_genes],
        "geneformer_v1_10m": [gf_cov(g) is not None for g in pert_genes],
        "uce": [g in emb["uce_esm2_input"] for g in pert_genes],
        "expr_in_readout": [g in cnt for g in pert_genes],
    }
    inter = [all(cov[k][i] for k in cov) for i in range(len(pert_genes))]
    inter_fm = [all(cov[k][i] for k in ("scgpt_cp", "geneformer_v1_10m", "uce")) for i in range(len(pert_genes))]
    gs_inter = {g for g, ok in zip(pert_genes, inter) if ok}
    d = {"n_conditions": len(conds), "n_single": sum("+" not in c for c in conds), "n_double": sum("+" in c for c in conds),
         "n_perturbed_genes": len(pert_genes), "n_readout_genes": len(sym), "gene_id_examples": gid[:3],
         "n_duplicated_readout_symbols": len(dup), "duplicated_symbols_that_are_perturbed": sorted(set(dup) & set(pert_genes)),
         "coverage_genes": {k: int(sum(v)) for k, v in cov.items()},
         "geneformer_mapping_route": dict(collections.Counter(str(gf_cov(g)) for g in pert_genes)),
         "n_genes_intersection_all": int(sum(inter)), "n_genes_intersection_FM_only": int(sum(inter_fm)),
         "n_conditions_intersection_all": sum(all(g in gs_inter for g in c.split("+")) for c in conds),
         "n_single_conditions_intersection_all": sum(("+" not in c) and c in gs_inter for c in conds),
         "n_double_conditions_intersection_all": sum(("+" in c) and all(g in gs_inter for g in c.split("+")) for c in conds),
         "not_covered_examples": {k: [g for g, ok in zip(pert_genes, v) if not ok][:15] for k, v in cov.items()},
         }
    if name != "norman":
        d["corum_components_all_perturbed"] = components(pert_genes)
        d["corum_components_intersection"] = components(sorted(gs_inter))
        for cap in (20, 50, 100):
            d[f"corum_components_intersection_cap{cap}"] = components(sorted(gs_inter), cap)
    D[name] = d
    D[name + "__sets"] = {"pert": set(pert_genes), "inter": gs_inter, "readout_id": set(gid), "readout_sym": set(sym)}
k, r = D["replogle_k562_essential__sets"], D["replogle_rpe1_essential__sets"]
out["cross_line"] = {"shared_perturbed_genes": len(k["pert"] & r["pert"]), "shared_perturbed_genes_intersection_both": len(k["inter"] & r["inter"]),
                     "shared_readout_gene_ids": len(k["readout_id"] & r["readout_id"]), "shared_readout_symbols": len(k["readout_sym"] & r["readout_sym"])}
out["datasets"] = {n: v for n, v in D.items() if not n.endswith("__sets")}
json.dump(out, open(f"{C}/results/DESIGN_DIAGNOSTICS.json", "w"), indent=1)
print(json.dumps(out, indent=1))
