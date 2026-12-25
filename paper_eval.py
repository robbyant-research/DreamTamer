"""Run or aggregate a four-seed paper main table for one backbone."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent


def panel(backend, horizon, panels):
    protocol = json.loads((ROOT/"splits/protocol.json").read_text())[backend]
    if backend == "ctrlworld":
        index = ROOT/"splits/ctrlworld.jsonl"
        ids = [str(json.loads(s)["dataset_index"]) for s in index.read_text().splitlines() if s.strip()]
    else:
        directory = panels if panels is not None else ROOT / "splits"
        ids = [line.strip() for line in (directory / f"{horizon}_ids.txt").read_text().splitlines() if line.strip()]
        if not ids or len(set(ids)) != len(ids):
            raise ValueError(f"Invalid or duplicate entries in {horizon} evaluation panel")
    return ids, protocol["seed_order"]


def table(directory, roles, ids, seeds, backend):
    from runner.paper_metrics import model_table
    result, reference = {}, {}
    expected = {(c,s) for c in ids for s in seeds}
    for role in roles:
        rows = {}
        for file in sorted((directory/role).glob("rank_*.jsonl")):
            for line in file.read_text().splitlines():
                row = json.loads(line)
                key = row["condition_id"],row["seed"]
                if key in rows:
                    raise ValueError(f"Duplicate result in {role}: {key}")
                rows[key] = row
                if "gt_sha256" in row or backend != "ctrlworld":
                    identity = row["gt_sha256"],row.get("gt_pairs")
                    if identity != reference.setdefault(key[0],identity):
                        raise ValueError(f"Mismatched GT or support for {key}")
        if rows.keys() != expected:
            raise ValueError(f"Incomplete or unexpected case/seed panel for {role}")
        result[role] = model_table(list(rows.values()),seeds,backend)
    variances = result["ours"]["variance"]
    return dict(cases=len(ids),seeds=seeds,models=result,variance_reduction_percent={
        role:{k:100*(1-variances[k]/v) if v else None for k,v in result[role]["variance"].items()}
        for role in roles if role!="ours"})


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--backend",required=True,choices=["genie","dreamdojo","ctrlworld"])
    p.add_argument("--data",type=Path,help="Raw AgiBot or aligned DROID dataset root")
    p.add_argument("--panels",type=Path,help="Optional directory overriding the bundled long_ids.txt")
    p.add_argument("--references",type=Path,help="Optional frozen FDCE reference directory from the paper")
    p.add_argument("--prep",type=Path,help="Optional existing Genie condition root")
    p.add_argument("--checkpoint",type=Path,help="DreamTamer checkpoint for this backbone")
    p.add_argument("--persistworld",type=Path,help="Official merged release for the DROID comparison")
    p.add_argument("--horizon",choices=["short","long"],help="AgiBot only; defaults to both horizons")
    p.add_argument("--gpus",type=int,default=1)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--report-only",action="store_true")
    p.add_argument("--role",choices=["base","ours","persistworld"],help=argparse.SUPPRESS)
    p.add_argument("--worker",action="store_true",help=argparse.SUPPRESS)
    a = p.parse_args()
    if a.backend == "ctrlworld" and a.horizon:
        p.error("DROID evaluates one fixed 14-interaction panel; omit --horizon")
    horizons = ["droid"] if a.backend=="ctrlworld" else ([a.horizon] if a.horizon else ["short","long"])
    panels = {h:panel(a.backend,h,a.panels) for h in horizons}
    if a.worker:
        from runner.paper_worker import run
        ids,seeds = panels[horizons[0]]
        run(a,ids,seeds)
        return
    roles = {"base":None, "ours":a.checkpoint}
    if a.backend=="ctrlworld":
        roles["persistworld"] = a.persistworld
    if not a.report_only:
        if not a.data or not a.data.is_dir() or a.gpus < 1:
            p.error("Supply a dataset directory and a positive --gpus count")
        for role,path in roles.items():
            if role != "base" and (path is None or not path.is_file()):
                p.error(f"Supply a checkpoint file for {role}")
    result = {}
    for horizon,(ids,seeds) in panels.items():
        folder = a.output/horizon
        if not a.report_only:
            for role,path in roles.items():
                out = folder/role
                out.mkdir(exist_ok=True,parents=True)
                cmd = [sys.executable,"-m","torch.distributed.run","--standalone",f"--nproc-per-node={a.gpus}",
                       str(Path(__file__).resolve()),"--worker","--role",role,"--backend",a.backend,"--data",str(a.data),"--output",str(out)]
                if horizon != "droid":
                    cmd += ["--horizon",horizon]
                for flag,value in (("--checkpoint",path),("--panels",a.panels),("--prep",a.prep),("--references",a.references)):
                    if value is not None:
                        cmd.extend([flag,str(value)])
                subprocess.run(cmd,check=True)
        result[horizon] = table(folder,roles,ids,seeds,a.backend)
    target = a.output/("main_table_"+("_".join(horizons))+".json")
    target.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    columns = ["psnr","lpips","ssim"]
    views = {"genie":["head","wrist"], "ctrlworld":["external","wrist"], "dreamdojo":["head"]}[a.backend]
    keys = [f"{view}/{metric}" for view in views for metric in columns]
    if a.backend != "ctrlworld":
        keys.append("fdce")
    lines = [f"# {a.backend} main table", ""]
    for horizon,summary in result.items():
        lines.extend([f"## {horizon} ({summary['cases']} cases × 4 seeds)", "",
                      "| Statistic | Model / reference | " + " | ".join(keys) + " |",
                      "|" + "---|" * (2+len(keys))])
        for stat in ("mean","worst"):
            for role,model in summary["models"].items():
                lines.append(f"| {stat} | {role} | " + " | ".join(f"{model[stat][k]:.4f}" for k in keys) + " |")
        for role,reduction in summary["variance_reduction_percent"].items():
            cells = ["n/a" if reduction[k] is None else f"{reduction[k]:.2f}" for k in keys]
            lines.append(f"| variance reduction (%) | ours vs {role} | " + " | ".join(cells) + " |")
        lines.append("")
    target.with_suffix(".md").write_text("\n".join(lines)+"\n")
    print(target)


if __name__ == "__main__":
    main()
