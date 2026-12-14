"""Create a compact archive of the completed ablations and their provenance."""

import hashlib
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import pandas as pd

from evaluate import ROOT, prior


def package():
    selected=json.loads((ROOT/"selection.json").read_text())
    if selected["completed_epochs"] != 5:
        raise ValueError("Incomplete training history")
    scores=pd.read_csv(ROOT/"epoch_metrics.csv")
    assert len(scores.query("run.str.startswith('graph_') and domain=='glyco_A'",engine="python"))==8
    archive_files=[p for p in ROOT.iterdir() if p.suffix in {".py",".sh",".csv",".json",".md"}]
    archive_files.extend(ROOT.glob("figures/*"))
    freeze = prior.sha(prior.BENCHMARK/"benchmark_manifest.csv")
    split = prior.sha(ROOT/"training/split.json")
    history = ROOT/"training/metrics.jsonl"
    old = prior.TEST/"qcell_pair_relative/config.json"
    original=json.loads(old.read_text())
    training=json.loads((ROOT/"training/config.json").read_text())
    for field in ("force_weight","relative_weight","epochs","lr","data","split","smoke"):
        assert original[field]==training[field],field
    assert training["energy_weight"]==0
    assert json.loads((ROOT/"training/split.json").read_text()) == json.loads((prior.TEST/"qcell_pair_relative/split.json").read_text())
    log = ROOT/"EXPERIMENT_LOG.md"
    log.write_text("\n".join([
        "# Final ablation experiment log", "",
        "## Training and evaluation", "",
        "- Trained once in a regular-user systemd service on an NVIDIA A800. Training used the original QCell split, seed, batch pair iterator, optimizer and update count.",
        "- The new setting was an absolute energy weight of zero. Saved epochs 1–5 and optimizer steps 10, 100 and 500.",
        "- Task 7 reused archived historical predictions. Early full-graph glycopeptide predictions were completed on CPU. Remaining evaluations moved to CUDA with the same batch sizes, after the GPU graph comparison. Numerical parity was checked separately.",
        "- Model selection used QCell validation centered energy MAE plus ten times the force MAE, both in atomic units.",
        f"- Selected epoch {selected['selected_epoch']}. Retention evaluation uses three archived SPICE subsets.",
        "- Earlier trial setup discovered the current checkpoint forward requires explicit edges. The comparison supplies the legacy radius-graph output to the same present-day forward call.",
        "", "## Input identities", "",
        f"- Frozen geometry manifest SHA-256 `{freeze}`. Each frozen geometry was verified by the existing loader.",
        f"- Copied QCell split file SHA-256 `{split}`. It has the same JSON content as the original relative run split.",
        f"- Training history SHA-256 `{hashlib.sha256(history.read_bytes()).hexdigest()}`.",
        "- Other model identities and checkpoint hashes appear in `checkpoint_manifest.json`.",
        "", "## Archive contents", "",
        "Source scripts, model selection history, aggregate and per-atom graph summaries, figures and the report are archived. Model weights, raw datasets and bulk atomwise prediction tables remain in the working directory.", ""]))
    archive_files.append(log)
    archive_files = sorted(set(archive_files))
    output=ROOT/"LiTEN_final_ablation_results.zip"
    temp=output.with_suffix(".pending")
    with ZipFile(temp,"w",compression=ZIP_DEFLATED) as z:
        for path in archive_files:
            z.write(path,f"final_ablation/{path.relative_to(ROOT)}")
        z.write(history,"final_ablation/training_metrics.jsonl")
        z.write(prior.TEST/"finetune_qcell_relative.py","finetune_qcell_relative.py")
    with ZipFile(temp) as z:
        assert z.testzip() is None and len(z.namelist())==len(archive_files)+2
    temp.replace(output)
    print(output)


if __name__=="__main__":
    package()
