"""Worker pipeline routing uploaded media through synthetic stub modules."""

from typing import Dict, List

from services.common.config import get_settings
from services.common.schemas import ModuleSignal

from .sanitizer import MediaKind
from .stubs import (
    StubANPRAnalyzer,
    StubAnalyzer,
    StubAudioSignalGenerator,
    StubLoadAnalyzer,
    StubSmokeAnalyzer,
    StubThermalBodyAnalyzer,
    StubThermalWheelAnalyzer,
    StubVisualBodyAnalyzer,
    StubVisualWheelAnalyzer,
    WorkerAnalysisJob,
)


class IngestionWorker:
    """Routes ingested media artifacts to independent stub analyzers (no real models)."""

    def __init__(self) -> None:
        self._analyzers: Dict[str, StubAnalyzer] = {
            "anpr": StubANPRAnalyzer(),
            "thermal_wheel": StubThermalWheelAnalyzer(),
            "thermal_body": StubThermalBodyAnalyzer(),
            "visual_wheel": StubVisualWheelAnalyzer(),
            "visual_body": StubVisualBodyAnalyzer(),
            "smoke_flag": StubSmokeAnalyzer(),
            "load": StubLoadAnalyzer(),
            "acoustic": StubAudioSignalGenerator(),
        }

    def select_modules_for_media(self, media_kind: MediaKind, metadata: Dict) -> List[str]:
        if media_kind in ("image", "video"):
            mods = ["anpr", "visual_wheel", "visual_body", "smoke_flag"]
        elif media_kind == "thermal_frame":
            mods = ["thermal_wheel", "thermal_body"]
        elif media_kind == "audio":
            mods = ["acoustic"]
        else:
            mods = ["anpr"]

        if "measured_gvw_kg" in metadata and "load" not in mods:
            mods.append("load")
        return mods

    def analyze(self, job: WorkerAnalysisJob) -> List[ModuleSignal]:
        """Run selected stub modules independently; fail closed in production env."""
        cfg = get_settings()
        if cfg.env.lower() == "production" or cfg.worker_mode != "stub":
            raise RuntimeError(
                "Stub worker analyzers are blocked when KRSIP_ENV=production or KRSIP_WORKER_MODE!=stub."
            )
        target_modules = self.select_modules_for_media(job.media_kind, job.metadata)
        signals: List[ModuleSignal] = []
        for mod in target_modules:
            analyzer = self._analyzers[mod]
            signals.append(analyzer.analyze(job))
        return signals
