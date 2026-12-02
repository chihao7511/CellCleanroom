"""Record the SHA-256 of PROTOCOL.md with the UTC time, the state at recording and the hashes of code and inputs.
Refuses to run twice or after any fit / reference forward pass of this workstream."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import g1_common as g

target = g.G1 / "PROTOCOL.sha256.json"
g.need(not target.exists(), "Protocol already hashed")
g.need(not (g.G1 / "results/fits").exists() and not (g.G1 / "results/gate_b2").exists() and not (g.G1 / "results/gate_determinism").exists()
       and not (g.G1 / "results/equivalence_gate").exists() and not any((g.G1 / "runs").iterdir()), "Fits, gates or encoder jobs already exist")
scripts = {p.name: g.sha(p) for p in sorted(g.HERE.iterdir()) if p.is_file()}
g.write_new(target, dict(file="PROTOCOL.md", sha256=g.sha(g.G1 / "PROTOCOL.md"), recorded_utc=g.now(), bytes=(g.G1 / "PROTOCOL.md").stat().st_size, host=__import__("socket").gethostname(),
    state_at_recording=dict(reference_encoder_forward_passes=0, gate_encoder_forward_passes=0, classifier_fits_on_study_data=0, predictions_for_query_cells=0, query_level_scores_seen=0,
        read_before_recording="metadata, identifiers, gene axes, raw count values (00_explore_inputs.py, 01_build_inputs.py); synthetic self-tests of fit, scoring and replay code",
        known_from_other_workstreams="B2 expression-only results on its 89,004-cell query; D within-cohort results"),
    scripts_sha256=scripts, inputs_materialized_sha256=g.sha(g.G1 / "data/MATERIALIZED.json"),
    selftests={n: g.sha(g.G1 / "logs" / n) for n in ("selftest_fit.log", "selftest_score.log", "selftest_replay.log")}))
print(target.read_text())
