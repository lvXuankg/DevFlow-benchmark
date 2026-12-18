"""Unit tests for src/reporting/export_reports.py and human_calibration.py."""

from __future__ import annotations

import builtins
import csv
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.reporting import export_reports, human_calibration  # noqa: E402


def _sample_snapshot() -> dict[str, Any]:
    return {
        "generated_at_utc": "2026-12-18T00:00:00Z",
        "source_api_url": "http://localhost:8100",
        "categories": ["ci_summary", "ci_clustering"],
        "baseline_run_meta": {
            "base-ci": {"trials": 3, "dev_sample_count": 39, "eval_sample_count": 38},
            "base-cl": {"trials": 3, "dev_sample_count": 60, "eval_sample_count": 60},
        },
        "leaderboards": {
            "ci_summary": {
                "category": "ci_summary",
                "baseline_score": 39.31,
                "pareto_frontier_cost": ["base-ci", "v4-ci"],
                "entries": [
                    {
                        "rank": 1,
                        "submission_id": "v4-ci",
                        "slug": "gladiator_ci-ci-summary-v4",
                        "agent_name": "Gladiator CI",
                        "version_tag": "v4",
                        "parent_id": "base-ci",
                        "is_baseline": False,
                        "is_promoted": True,
                        "is_pareto_optimal": True,
                        "model": "cx/gpt-6.1-terra",
                        "provider": "9router",
                        "reasoning_effort": "low",
                        "temperature": 0.0,
                        "dev_score_mean": 82.55,
                        "dev_score_std": 0.12,
                        "eval_score_mean": 83.07,
                        "eval_score_std": 0.05,
                        "delta_vs_baseline": 43.76,
                        "delta_vs_baseline_dev": 41.76,
                        "overfit_gap": -0.52,
                        "overfit_severity": "none",
                        "p95_latency_ms": 4491.3,
                        "cost_per_1k_usd": 0.7381,
                        "key_metrics": {"format_pass_at_1": 100.0, "fallback_rate": 0.0, "g_eval": 4.52},
                    },
                    {
                        "rank": 2,
                        "submission_id": "base-ci",
                        "slug": "baseline-ci-summary-v0",
                        "agent_name": "DevFlow Production Baseline",
                        "version_tag": "v0",
                        "parent_id": None,
                        "is_baseline": True,
                        "is_promoted": True,
                        "is_pareto_optimal": True,
                        "model": "cx/gpt-6.1-terra",
                        "provider": "9router",
                        "reasoning_effort": "low",
                        "temperature": 0.2,
                        "dev_score_mean": 40.79,
                        "dev_score_std": 0.05,
                        "eval_score_mean": 39.31,
                        "eval_score_std": 0.14,
                        "delta_vs_baseline": 0.0,
                        "overfit_gap": 1.48,
                        "overfit_severity": "none",
                        "p95_latency_ms": 3163.57,
                        "cost_per_1k_usd": 0.3559,
                        "key_metrics": {"format_pass_at_1": 52.63, "fallback_rate": 47.37, "g_eval": 3.0},
                    },
                ],
            },
            "ci_clustering": {
                "category": "ci_clustering",
                "baseline_score": 72.90,
                "pareto_frontier_latency": ["base-cl", "v1-cl"],
                "entries": [
                    {
                        "rank": 1,
                        "submission_id": "v1-cl",
                        "slug": "gladiator_ci-ci-clustering-v1",
                        "agent_name": "Gladiator CI",
                        "version_tag": "v1",
                        "parent_id": "base-cl",
                        "is_baseline": False,
                        "is_promoted": True,
                        "is_pareto_optimal": True,
                        "model": "cx/gpt-6.1-terra",
                        "provider": "arena-embed",
                        "reasoning_effort": "none",
                        "temperature": 0.0,
                        "dev_score_mean": 98.21,
                        "dev_score_std": 0.0,
                        "eval_score_mean": 98.01,
                        "eval_score_std": 0.0,
                        "delta_vs_baseline": 25.11,
                        "overfit_gap": 0.20,
                        "overfit_severity": "none",
                        "p95_latency_ms": 1.14,
                        "cost_per_1k_usd": 0.0,
                        "key_metrics": {"vector_coverage": 100.0, "rr_at_1": 100.0, "mrr": 1.0},
                    },
                    {
                        "rank": 2,
                        "submission_id": "base-cl",
                        "slug": "baseline-ci-clustering-v0",
                        "agent_name": "DevFlow Production Baseline",
                        "version_tag": "v0",
                        "parent_id": None,
                        "is_baseline": True,
                        "is_promoted": True,
                        "is_pareto_optimal": True,
                        "model": "cx/gpt-6.1-terra",
                        "provider": "9router",
                        "reasoning_effort": "none",
                        "temperature": 0.2,
                        "dev_score_mean": 79.32,
                        "dev_score_std": 0.0,
                        "eval_score_mean": 72.90,
                        "eval_score_std": 0.0,
                        "delta_vs_baseline": 0.0,
                        "overfit_gap": 6.42,
                        "overfit_severity": "warning",
                        "p95_latency_ms": 0.0,
                        "cost_per_1k_usd": 0.0,
                        "key_metrics": {"vector_coverage": 0.0, "rr_at_1": 35.71, "mrr": 0.3571},
                    },
                ],
            },
        },
    }


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as fh:
        for row in rows:
            fh.write(json.dumps(row) + "\n")


def test_export_reports_cli_and_outputs(tmp_path: Path) -> None:
    snap_path = tmp_path / "snapshot.json"
    snap_path.write_text(json.dumps(_sample_snapshot()), encoding="utf-8")
    out_dir = tmp_path / "reports"

    rc = export_reports.main(["--input-json", str(snap_path), "--out-dir", str(out_dir)])
    assert rc == 0

    t1_csv = out_dir / "table1_backbone_comparison.csv"
    t1_md = out_dir / "table1_backbone_comparison.md"
    t2_csv = out_dir / "table2_ablation_all.csv"
    t2_md = out_dir / "table2_ablation_all.md"
    assert t1_csv.exists() and t1_md.exists() and t2_csv.exists() and t2_md.exists()

    with t1_csv.open(encoding="utf-8") as fh:
        t1_rows = list(csv.DictReader(fh))
    assert len(t1_rows) == 3  # 2 baseline tasks + 1 overall_mean row
    overall = [r for r in t1_rows if r["row_type"] == "overall_mean"][0]
    assert float(overall["eval_score_mean"]) == pytest.approx(56.11, abs=0.01)

    md1_text = t1_md.read_text(encoding="utf-8")
    assert "T-079 AC2" in md1_text
    assert "cx/gpt-6.1-terra" in md1_text

    with t2_csv.open(encoding="utf-8") as fh:
        t2_rows = list(csv.DictReader(fh))
    assert len(t2_rows) == 4
    assert t2_rows[0]["slug"] == "gladiator_ci-ci-summary-v4"
    assert float(t2_rows[0]["delta_vs_v0_eval"]) == pytest.approx(43.76)

    md2_text = t2_md.read_text(encoding="utf-8")
    assert "Gladiator CI" in md2_text
    assert "[warning]" in md2_text

    png = out_dir / "pareto_frontier.png"
    assert png.exists() and png.stat().st_size > 1000


def test_render_pareto_handles_missing_matplotlib(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    real_import = builtins.__import__

    def fake_import(name: str, *args: Any, **kwargs: Any) -> Any:
        if name == "matplotlib" or name.startswith("matplotlib."):
            raise ImportError("simulated missing matplotlib")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", fake_import)
    ok = export_reports.render_pareto_frontier(_sample_snapshot(), tmp_path / "p.png")
    assert ok is False
    assert not (tmp_path / "p.png").exists()


def test_human_calibration_blocks_eval_paths_and_records(tmp_path: Path) -> None:
    eval_dir = tmp_path / "eval"
    eval_dir.mkdir()
    with pytest.raises(ValueError, match="Sealed Eval Vault"):
        human_calibration.assert_dev_only_path(eval_dir / "ci_summary_quick.jsonl")

    sealed_dir = tmp_path / "sealed_eval"
    sealed_dir.mkdir()
    with pytest.raises(ValueError, match="Sealed Eval Vault"):
        human_calibration.assert_dev_only_path(sealed_dir / "project_qa.jsonl")

    sneaky_file = tmp_path / "dev" / "project_qa_quick.jsonl"
    _write_jsonl(sneaky_file, [{"id": "x1", "split": "eval", "input": "secret"}])
    with pytest.raises(ValueError, match="expected 'dev'"):
        human_calibration.load_dev_split_items(sneaky_file)


def test_human_calibration_export_is_blind_deterministic_and_redacted(tmp_path: Path) -> None:
    dev_dir = tmp_path / "dev"
    items: list[dict[str, Any]] = []
    for i in range(40):
        src = "src_a" if i < 20 else "src_b"
        ans = (i % 2 == 0)
        items.append(
            {
                "id": f"pqa-{i:03d}",
                "category": "project_qa",
                "split": "dev",
                "source": src,
                "input": f"Question {i} using token ghp_1234567890abcdefghij1234567890abcd",
                "context": {"count": i},
                "ground_truth": {"answer": f"SECRET_GT_{i}", "answerable": ans},
            }
        )
    _write_jsonl(dev_dir / "project_qa_quick.jsonl", items)

    preds = tmp_path / "dev_preds.jsonl"
    _write_jsonl(
        preds,
        [
            {
                "split": "dev",
                "category": "project_qa",
                "sample_id": f"pqa-{i:03d}",
                "submission_id": "sub-alpha-999",
                "agent_name": "SecretAgentName",
                "version_tag": "v99",
                "candidate_output": f"Answer {i}",
                "metrics_snapshot": {"ragas_faithfulness": 1.0 if i % 2 == 0 else 0.25},
            }
            for i in range(40)
        ],
    )

    out1 = tmp_path / "cal1"
    out2 = tmp_path / "cal2"
    res1 = human_calibration.export_calibration_sheets(
        dev_dir=dev_dir,
        out_dir=out1,
        tasks=["project_qa"],
        min_samples=16,
        max_samples=16,
        seed=42,
        predictions_path=preds,
    )
    human_calibration.export_calibration_sheets(
        dev_dir=dev_dir,
        out_dir=out2,
        tasks=["project_qa"],
        min_samples=16,
        max_samples=16,
        seed=42,
        predictions_path=preds,
    )

    sheet1 = (out1 / "project_qa_human_sheet.csv").read_text(encoding="utf-8")
    sheet2 = (out2 / "project_qa_human_sheet.csv").read_text(encoding="utf-8")
    assert sheet1 == sheet2
    assert res1["tasks"]["project_qa"]["exported_samples"] == 16
    assert res1["tasks"]["project_qa"]["with_candidate_output"] == 16
    assert res1["tasks"]["project_qa"]["strata_counts"] == {
        "src_a|answerable": 4,
        "src_a|unanswerable": 4,
        "src_b|answerable": 4,
        "src_b|unanswerable": 4,
    }

    # Verify blindness & secret redaction in the human CSV.
    assert "SecretAgentName" not in sheet1
    assert "sub-alpha-999" not in sheet1
    assert "v99" not in sheet1
    assert "SECRET_GT_" not in sheet1
    assert "ghp_1234567890" not in sheet1

    key_data = json.loads((out1 / ".blind_key.json").read_text(encoding="utf-8"))
    assert len(key_data["entries"]) == 16
    sample_entry = next(iter(key_data["entries"].values()))
    assert sample_entry["agent_name"] == "SecretAgentName"
    assert sample_entry["auto_metric"] == "ragas_faithfulness"


def test_human_calibration_score_metrics_and_edge_cases(tmp_path: Path) -> None:
    key_path = tmp_path / ".blind_key.json"
    key_data = {
        "entries": {
            "CIS-001": {"auto_score": 5.0, "auto_scale": "1_5", "auto_binary_pass": 1},
            "CIS-002": {"auto_score": 4.0, "auto_scale": "1_5", "auto_binary_pass": 1},
            "CIS-003": {"auto_score": 2.0, "auto_scale": "1_5", "auto_binary_pass": 0},
            "CIS-004": {"auto_score": 1.0, "auto_scale": "1_5", "auto_binary_pass": 0},
        }
    }
    key_path.write_text(json.dumps(key_data), encoding="utf-8")

    # 1. Perfect agreement
    sheet_perf = tmp_path / "perf.csv"
    with sheet_perf.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["blind_id", "human_score_1_5", "human_binary_pass"])
        w.writeheader()
        w.writerows(
            [
                {"blind_id": "CIS-001", "human_score_1_5": "5", "human_binary_pass": "1"},
                {"blind_id": "CIS-002", "human_score_1_5": "4", "human_binary_pass": "pass"},
                {"blind_id": "CIS-003", "human_score_1_5": "2", "human_binary_pass": "0"},
                {"blind_id": "CIS-004", "human_score_1_5": "1", "human_binary_pass": "fail"},
            ]
        )
    res_perf = human_calibration.score_calibration_sheet(sheet_perf, key_path=key_path)
    assert res_perf["cohen_kappa_binary"] == 1.0
    assert res_perf["cohen_kappa_quadratic"] == 1.0
    assert res_perf["spearman_rho"] == 1.0
    assert res_perf["meets_target"] is True

    # 2. Empty / unannotated sheet
    sheet_empty = tmp_path / "empty.csv"
    with sheet_empty.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["blind_id", "human_score_1_5", "human_binary_pass"])
        w.writeheader()
        w.writerow({"blind_id": "CIS-001", "human_score_1_5": "", "human_binary_pass": ""})
    res_empty = human_calibration.score_calibration_sheet(sheet_empty, key_path=key_path)
    assert res_empty["n_paired_binary"] == 0
    assert res_empty["cohen_kappa_binary"] is None
    assert res_empty["meets_target"] is False

    # 3. Constant-label human-vs-human (no NaN)
    sheet_c = tmp_path / "const.csv"
    with sheet_c.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["blind_id", "human_score_1_5", "human_binary_pass"])
        w.writeheader()
        for bid in ("CIS-001", "CIS-002"):
            w.writerow({"blind_id": bid, "human_score_1_5": "5", "human_binary_pass": "1"})
    res_c = human_calibration.score_calibration_sheet(sheet_c, sheet_b_path=sheet_c)
    assert res_c["mode"] == "human_vs_human"
    assert res_c["cohen_kappa_binary"] == 1.0
    assert res_c["cohen_kappa_quadratic"] == 1.0
    assert res_c["spearman_rho"] is None


def test_blind_key_is_gitignored() -> None:
    proc = subprocess.run(
        ["git", "check-ignore", "-q", "results/calibration/.blind_key.json"],
        cwd=REPO_ROOT,
        check=False,
    )
    assert proc.returncode == 0
