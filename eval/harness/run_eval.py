"""Evaluation harness for KRSIP Phase 0 & Phase 1.

Replays labelled synthetic passes across conditions and writes precision/recall
reports to eval/reports/.
"""

import json
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

from data.synthetic.generator import generate_synthetic_passes
from services.common.config import load_pilot_site_config
from services.risk_engine.engine import RiskAssessmentEngine


def _prf(tp: int, fp: int, fn: int, tn: int) -> Dict[str, Any]:
    precision = round(tp / (tp + fp), 4) if (tp + fp) > 0 else 0.0
    recall = round(tp / (tp + fn), 4) if (tp + fn) > 0 else 0.0
    f1 = (
        round((2 * precision * recall) / (precision + recall), 4)
        if (precision + recall) > 0
        else 0.0
    )
    far = round(fp / (fp + tn), 4) if (fp + tn) > 0 else 0.0
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "false_alarm_rate": far,
    }


def run_evaluation(sample_count: int = 120) -> Dict[str, Any]:
    site_cfg = load_pilot_site_config()
    engine = RiskAssessmentEngine(site_cfg)
    samples = generate_synthetic_passes(count=sample_count, seed=20261205)

    overall_counts = {"tp": 0, "fp": 0, "fn": 0, "tn": 0}
    load_counts = {"tp": 0, "fp": 0, "fn": 0, "tn": 0}
    thermal_counts = {"tp": 0, "fp": 0, "fn": 0, "tn": 0}
    by_condition: Dict[str, Dict[str, int]] = defaultdict(lambda: {"tp": 0, "fp": 0, "fn": 0, "tn": 0})
    failure_cases: List[Dict[str, Any]] = []
    missing_sensor_confidences: List[float] = []
    full_sensor_confidences: List[float] = []

    for sample in samples:
        event = engine.assess_pass(
            pass_id=sample.pass_id,
            site_id=site_cfg.site.site_id,
            signals=sample.signals,
            vehicle_profile=sample.profile,
        )
        pred_flagged = event.risk_level in ("medium", "high")
        actual = sample.expected_high_or_medium_risk

        if pred_flagged and actual:
            overall_counts["tp"] += 1
            by_condition[sample.condition]["tp"] += 1
        elif pred_flagged and not actual:
            overall_counts["fp"] += 1
            by_condition[sample.condition]["fp"] += 1
            failure_cases.append(
                {
                    "pass_id": sample.pass_id,
                    "type": "false_positive",
                    "scenario": sample.scenario,
                    "condition": sample.condition,
                    "risk_score": event.risk_score,
                }
            )
        elif not pred_flagged and actual:
            overall_counts["fn"] += 1
            by_condition[sample.condition]["fn"] += 1
            failure_cases.append(
                {
                    "pass_id": sample.pass_id,
                    "type": "false_negative",
                    "scenario": sample.scenario,
                    "condition": sample.condition,
                    "risk_score": event.risk_score,
                }
            )
        else:
            overall_counts["tn"] += 1
            by_condition[sample.condition]["tn"] += 1

        if event.missing_modules:
            missing_sensor_confidences.append(event.overall_confidence)
        else:
            full_sensor_confidences.append(event.overall_confidence)

        sig_map = {s.module: s for s in event.signals}
        if "load" in sig_map:
            pred_load = sig_map["load"].finding in ("overload_warning", "overload_critical")
            if pred_load and sample.expected_overload:
                load_counts["tp"] += 1
            elif pred_load and not sample.expected_overload:
                load_counts["fp"] += 1
            elif not pred_load and sample.expected_overload:
                load_counts["fn"] += 1
            else:
                load_counts["tn"] += 1

        if "thermal_wheel" in sig_map:
            pred_therm = sig_map["thermal_wheel"].finding in (
                "brake_thermal_warning",
                "brake_overheat_critical",
                "brake_thermal_critical_asymmetry",
            )
            if pred_therm and sample.expected_thermal_anomaly:
                thermal_counts["tp"] += 1
            elif pred_therm and not sample.expected_thermal_anomaly:
                thermal_counts["fp"] += 1
            elif not pred_therm and sample.expected_thermal_anomaly:
                thermal_counts["fn"] += 1
            else:
                thermal_counts["tn"] += 1

    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "dataset": "synthetic_vidyasagar_setu_phase1",
        "sample_count": sample_count,
        "overall_risk_engine": _prf(**overall_counts),
        "modules": {
            "load_verification": _prf(**load_counts),
            "thermal_screening": _prf(**thermal_counts),
        },
        "by_condition": {cond: _prf(**counts) for cond, counts in sorted(by_condition.items())},
        "confidence_sanity": {
            "mean_full_sensor_confidence": round(
                sum(full_sensor_confidences) / max(1, len(full_sensor_confidences)), 4
            ),
            "mean_missing_sensor_confidence": round(
                sum(missing_sensor_confidences) / max(1, len(missing_sensor_confidences)), 4
            ),
        },
        "failure_cases_sample": failure_cases[:10],
    }
    return report


def write_reports(report: Dict[str, Any], out_dir: Path = Path("eval/reports")) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "phase1_baseline_metrics.json"
    md_path = out_dir / "phase1_baseline_eval.md"

    json_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    ov = report["overall_risk_engine"]
    ld = report["modules"]["load_verification"]
    th = report["modules"]["thermal_screening"]
    cs = report["confidence_sanity"]

    lines = [
        "# KRSIP Phase 1 Baseline Evaluation Report",
        "",
        f"- **Generated:** `{report['generated_at']}`",
        f"- **Dataset:** `{report['dataset']}` (`N = {report['sample_count']}` synthetic passes)",
        "",
        "## Summary Metrics",
        "",
        "| Component | Precision | Recall | F1 | False Alarm Rate |",
        "|---|---|---|---|---|",
        f"| **Risk Engine (Overall)** | {ov['precision']:.4f} | {ov['recall']:.4f} | {ov['f1']:.4f} | {ov['false_alarm_rate']:.4f} |",
        f"| **Load Verification** | {ld['precision']:.4f} | {ld['recall']:.4f} | {ld['f1']:.4f} | {ld['false_alarm_rate']:.4f} |",
        f"| **Thermal Screening** | {th['precision']:.4f} | {th['recall']:.4f} | {th['f1']:.4f} | {th['false_alarm_rate']:.4f} |",
        "",
        "## Condition Breakdown",
        "",
        "| Condition | Precision | Recall | F1 | False Alarm Rate |",
        "|---|---|---|---|---|",
    ]
    for cond, m in report["by_condition"].items():
        lines.append(
            f"| `{cond}` | {m['precision']:.4f} | {m['recall']:.4f} | {m['f1']:.4f} | {m['false_alarm_rate']:.4f} |"
        )
    lines.extend(
        [
            "",
            "## Graceful Degradation Check (Missing Sensors)",
            f"- Mean confidence with all 3 pilot sensors: **{cs['mean_full_sensor_confidence']:.4f}**",
            f"- Mean confidence with missing sensor(s): **{cs['mean_missing_sensor_confidence']:.4f}**",
            "",
            "## Known Limitations & Failure Cases",
            f"- Total misclassified passes in synthetic run: **{len(report['failure_cases_sample'])}** (sampled up to 10).",
            "- Synthetic evaluation measures rule calibration and missing-signal behavior; real field precision/recall must be measured once Vidyasagar Setu pilot hardware and inspector outcomes are available.",
        ]
    )
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    metrics = run_evaluation()
    write_reports(metrics)
    print(json.dumps(metrics["overall_risk_engine"], indent=2))
