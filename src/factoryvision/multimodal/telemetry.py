"""Synthetic demonstration metadata. Never treat as measured plant telemetry."""

from __future__ import annotations

from pydantic import BaseModel, Field

SYNTHETIC_LABEL = "synthetic demonstration metadata"


class SyntheticTelemetry(BaseModel):
    machine_id: str = "LINE-A-CNC-07"
    line_id: str = "assembly-3"
    spindle_speed: float = 4200.0
    vibration: float = 2.4
    temperature: float = 41.0
    feed_rate: float = 180.0
    tool_age_hours: float = 37.0
    shift: str = "B"
    source: str = Field(default=SYNTHETIC_LABEL)

    def as_prompt_block(self) -> str:
        return (
            f"{SYNTHETIC_LABEL}: machine_id={self.machine_id}, line_id={self.line_id}, "
            f"spindle_speed={self.spindle_speed}, vibration={self.vibration}, "
            f"temperature={self.temperature}, feed_rate={self.feed_rate}, "
            f"tool_age_hours={self.tool_age_hours}, shift={self.shift}"
        )
