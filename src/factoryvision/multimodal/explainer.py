"""Optional explanation layer. Does NOT decide pass/fail.

A real VLM is not downloaded on this 16 GB Apple Silicon machine (disk/RAM).
The protocol remains so a CUDA/VLM host can swap in a model later.
"""

from __future__ import annotations

from typing import Protocol

from factoryvision.inference.schema import InspectionResult
from factoryvision.multimodal.telemetry import SYNTHETIC_LABEL, SyntheticTelemetry


class VisionLanguageExplainer(Protocol):
    def explain(
        self,
        result: InspectionResult,
        telemetry: SyntheticTelemetry | None = None,
    ) -> tuple[str, list[str]]:
        """Return (narrative, possible_contributors). Never a pass/fail decision."""


class TemplateExplainer:
    """Deterministic, auditable template. No weights."""

    def explain(
        self,
        result: InspectionResult,
        telemetry: SyntheticTelemetry | None = None,
    ) -> tuple[str, list[str]]:
        n_regions = len(result.regions)
        status = (
            "Detected visual anomaly"
            if result.is_anomalous
            else "No visual anomaly above threshold"
        )
        lines = [
            f"{status} (image score {result.anomaly_score:.4f} vs validation threshold {result.threshold:.4f}).",
            f"Defect candidate regions (connected components on the anomaly map): {n_regions}.",
            "Pass/fail is produced only by the visual anomaly detector. This text is interpretation, not a verdict.",
            "A defect image cannot by itself prove a machine root cause.",
        ]
        contributors: list[str] = []
        if telemetry is not None:
            lines.append(telemetry.as_prompt_block())
            contributors = _hypotheses(result, telemetry)
            if contributors:
                lines.append(
                    "Possible operational contributors (hypotheses only, not causal proof): "
                    + "; ".join(contributors)
                )
        else:
            lines.append("No process telemetry was supplied.")
        lines.append("Human review is required before any process change.")
        return " ".join(lines), contributors


def _hypotheses(result: InspectionResult, telemetry: SyntheticTelemetry) -> list[str]:
    if not result.is_anomalous:
        return []
    ideas: list[str] = []
    if telemetry.vibration >= 2.0:
        ideas.append(
            "elevated vibration is a possible contributor to surface marks in machining "
            f"({SYNTHETIC_LABEL}; not evidence that vibration caused this defect)"
        )
    if telemetry.tool_age_hours >= 24:
        ideas.append(
            "high tool age could correlate with scratches or holes on some lines "
            f"({SYNTHETIC_LABEL}; inspect tool wear separately)"
        )
    if telemetry.temperature >= 40:
        ideas.append(
            f"higher reported temperature is a possible process covariate ({SYNTHETIC_LABEL})"
        )
    if not ideas:
        ideas.append(
            "no strong process flags in the supplied synthetic telemetry; "
            "treat visual finding as visual-only"
        )
    return ideas
