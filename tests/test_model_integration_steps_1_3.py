"""Tests for MODEL_INTEGRATION_PLAN.md Section 8 steps 1-3:
1. ModelRegistry & YOLO family switch (mocked model)
2. Two-engine ANPR with combination rule
3. Risk-engine explicit weights, optional_modules, and recommendation text
"""

import logging
import sys
from types import SimpleNamespace
from typing import Optional, Tuple

import numpy as np
import pytest

from services.anpr.detector import ANPRService, YOLODetectorWrapper
from services.anpr.ocr import EasyOCRReader, FastPlateOCR, combine_plate_ocr_engines
from services.common.config import ANPRThresholds, AppSettings, PilotSiteConfig, RiskEngineThresholds
from services.common.model_registry import ModelRegistry
from services.common.records_provider import MockVehicleRecordsProvider
from services.common.schemas import ModuleSignal, VehicleProfile
from services.risk_engine.engine import RiskAssessmentEngine, UnsupportedModuleError


class _FakeTensorItem:
    def __init__(self, val):
        self._val = val

    def tolist(self):
        return list(self._val)

    def item(self):
        return self._val


class _FakeBoxes:
    def __init__(self, xyxy_list, conf_list, cls_list):
        self.xyxy = [_FakeTensorItem(b) for b in xyxy_list]
        self.conf = [_FakeTensorItem(c) for c in conf_list]
        self.cls = [_FakeTensorItem(k) for k in cls_list]

    def __len__(self):
        return len(self.xyxy)


class _MockYOLOModel:
    def __init__(self, boxes: _FakeBoxes):
        self.boxes = boxes
        self.calls = []

    def predict(self, frame, conf=0.25, imgsz=640, device="cpu", verbose=False):
        self.calls.append({"conf": conf, "imgsz": imgsz, "device": device, "shape": frame.shape})
        return [SimpleNamespace(boxes=self.boxes)]


class _StubOCR:
    def __init__(
        self,
        engine_name: str,
        text: Optional[str],
        confidence: float,
        should_fail: bool = False,
    ) -> None:
        self.engine_name = engine_name
        self._text = text
        self._confidence = confidence
        self._should_fail = should_fail

    def read(self, crop: np.ndarray) -> Tuple[Optional[str], float]:
        if self._should_fail:
            raise RuntimeError(f"{self.engine_name} unavailable")
        return self._text, self._confidence


def test_model_registry_lazy_loading_caching_and_family_switch(tmp_path) -> None:
    plate_weights = tmp_path / "plate_yolo12s.pt"
    plate_weights.write_bytes(b"stub-weights")
    missing_smoke = tmp_path / "smoke_yolo12s.pt"

    load_counts = []
    mock_model = _MockYOLOModel(_FakeBoxes([[10, 10, 110, 50]], [0.91], [0]))

    def fake_loader(path: str):
        load_counts.append(path)
        return mock_model

    settings_y12 = AppSettings(
        detector_family="yolo12",
        device="cuda:0",
        plate_model_path=str(plate_weights),
        vehicle_model_path=str(tmp_path / "missing_vehicle.pt"),
        smoke_model_path=str(missing_smoke),
        wheel_thermal_model_path=str(tmp_path / "missing_wheel.pt"),
    )
    reg = ModelRegistry(settings=settings_y12, yolo_loader=fake_loader)
    frame = np.zeros((200, 300, 3), dtype=np.uint8)

    # First & second call use cached instance and forward device & imgsz
    det1 = reg.predict_boxes("plate", frame, conf=0.30, imgsz=512)
    det2 = reg.predict_boxes("plate", frame, conf=0.30, imgsz=512)
    assert len(det1) == 1 and len(det2) == 1
    assert len(load_counts) == 1
    assert mock_model.calls[0]["device"] == "cuda:0"
    assert mock_model.calls[0]["imgsz"] == 512

    # Missing weights return empty cleanly without crashing
    assert reg.predict_boxes("smoke", frame) == []
    avail = reg.report_availability()
    assert avail["plate"].exists is True and avail["plate"].loaded is True
    assert avail["plate"].detector_family == "yolo12"
    assert avail["smoke"].exists is False

    # Family switch to yolo11 fallback
    settings_y11 = AppSettings(detector_family="yolo11", device="cpu", plate_model_path=str(plate_weights))
    reg_y11 = ModelRegistry(settings=settings_y11, yolo_loader=fake_loader)
    assert reg_y11.detector_family == "yolo11"
    assert reg_y11.report_availability()["plate"].detector_family == "yolo11"

    # Mismatch warning when yolo12 points to yolov8 weights
    v8_weights = tmp_path / "license_plate_yolov8.pt"
    v8_weights.write_bytes(b"v8")
    reg_mismatch = ModelRegistry(
        settings=AppSettings(detector_family="yolo12", plate_model_path=str(v8_weights)),
        yolo_loader=fake_loader,
    )
    assert reg_mismatch.report_availability()["plate"].family_mismatch_warning is not None


def test_two_engine_ocr_combination_rules() -> None:
    crop = np.zeros((40, 140, 3), dtype=np.uint8)
    thresholds = ANPRThresholds()

    # 1. Both agree and pass Indian plate validation -> min confidence
    res_agree = combine_plate_ocr_engines(
        crop,
        primary=_StubOCR("fast_plate_ocr", "wb-01-ab-1234", 0.93),
        secondary=_StubOCR("easyocr", "WB01AB1234", 0.85),
        thresholds=thresholds,
    )
    assert res_agree.plate_text == "WB01AB1234"
    assert res_agree.confidence == 0.85
    assert res_agree.disagreed is False
    assert res_agree.degraded is False
    assert res_agree.model_a["engine"] == "fast_plate_ocr"
    assert res_agree.model_b["engine"] == "easyocr"

    # 2. Differ, only one passes validator -> pick the valid one
    res_resolved = combine_plate_ocr_engines(
        crop,
        primary=_StubOCR("fast_plate_ocr", "WB01AB1234", 0.89),
        secondary=_StubOCR("easyocr", "WB01A", 0.55),
        thresholds=thresholds,
    )
    assert res_resolved.plate_text == "WB01AB1234"
    assert res_resolved.confidence == 0.89
    assert res_resolved.disagreed is False

    # 3. Both pass validator with DIFFERENT plates -> route to manual_plate_check:models_disagree
    res_disagree = combine_plate_ocr_engines(
        crop,
        primary=_StubOCR("fast_plate_ocr", "WB01AB1234", 0.90),
        secondary=_StubOCR("easyocr", "WB02CD5678", 0.85),
        thresholds=thresholds,
    )
    assert res_disagree.plate_text is None
    assert res_disagree.disagreed is True
    assert res_disagree.confidence == pytest.approx(0.85 * 0.60, abs=1e-4)

    # 4. One engine unavailable -> use other with 0.7x confidence and degraded=True
    res_degraded = combine_plate_ocr_engines(
        crop,
        primary=_StubOCR("fast_plate_ocr", None, 0.0, should_fail=True),
        secondary=_StubOCR("easyocr", "WB01AB1234", 0.90),
        thresholds=thresholds,
    )
    assert res_degraded.plate_text == "WB01AB1234"
    assert res_degraded.degraded is True
    assert res_degraded.confidence == pytest.approx(0.90 * 0.70, abs=1e-4)

    # 5. One engine reads valid text and the other returns nothing -> reduced confidence
    res_single_read = combine_plate_ocr_engines(
        crop,
        primary=_StubOCR("fast_plate_ocr", "WB01AB1234", 0.90),
        secondary=_StubOCR("easyocr", None, 0.0),
        thresholds=thresholds,
    )
    assert res_single_read.plate_text == "WB01AB1234"
    assert res_single_read.agreement == "single_read_a"
    assert res_single_read.confidence < 0.90
    assert res_single_read.confidence == pytest.approx(0.90 * 0.85, abs=1e-4)


def test_anpr_service_screen_frame_with_dual_ocr_and_mock_yolo(tmp_path) -> None:
    plate_weights = tmp_path / "plate_yolo12s.pt"
    plate_weights.write_bytes(b"stub")
    mock_model = _MockYOLOModel(_FakeBoxes([[20, 30, 180, 90]], [0.92], [0]))

    reg = ModelRegistry(
        settings=AppSettings(detector_family="yolo12", device="cpu", plate_model_path=str(plate_weights)),
        yolo_loader=lambda _p: mock_model,
    )
    wrapper = YOLODetectorWrapper(registry=reg)
    records = MockVehicleRecordsProvider(
        extra_profiles={
            "WB01AB1234": VehicleProfile(
                plate="WB01AB1234",
                category="heavy_trailer",
                permitted_gvw_kg=35000,
                registration_year=2020,
                fitness_valid=True,
                puc_valid=True,
                insurance_valid=True,
            )
        }
    )
    frame = np.zeros((240, 320, 3), dtype=np.uint8)

    # Disagreement end-to-end produces manual_plate_check:models_disagree
    svc_disagree = ANPRService(
        records_provider=records,
        yolo_wrapper=wrapper,
        primary_ocr=_StubOCR("fast_plate_ocr", "WB01AB1234", 0.90),
        secondary_ocr=_StubOCR("easyocr", "WB02CD5678", 0.88),
    )
    sig, prof = svc_disagree.screen_frame(
        pass_id="PASS-DUAL-1",
        site_id="vidyasagar-setu-approach-east",
        sensor_id="CAM-VS-ANPR-01",
        frame=frame,
    )
    assert prof is None
    assert sig.plate == "UNREADABLE"
    assert sig.finding == "manual_plate_check:models_disagree"
    assert sig.score >= 0.45
    assert sig.metadata["model_a"]["text"] == "WB01AB1234"
    assert sig.metadata["model_b"]["text"] == "WB02CD5678"
    assert sig.metadata["detector_family"] == "yolo12"

    # Agreement end-to-end resolves vehicle profile
    svc_agree = ANPRService(
        records_provider=records,
        yolo_wrapper=wrapper,
        primary_ocr=_StubOCR("fast_plate_ocr", "WB01AB1234", 0.91),
        secondary_ocr=_StubOCR("easyocr", "WB01AB1234", 0.88),
    )
    sig2, prof2 = svc_agree.screen_frame(
        pass_id="PASS-DUAL-2",
        site_id="vidyasagar-setu-approach-east",
        sensor_id="CAM-VS-ANPR-01",
        frame=frame,
    )
    assert prof2 is not None and prof2.plate == "WB01AB1234"
    assert sig2.plate == "WB01AB1234"
    assert sig2.confidence == 0.88


def test_risk_engine_explicit_weights_optional_modules_and_recommendations() -> None:
    cfg = PilotSiteConfig()
    engine = RiskAssessmentEngine(site_config=cfg)

    pilot_signals = [
        ModuleSignal(
            pass_id="PASS-W1",
            site_id="vidyasagar-setu-approach-east",
            sensor_id="CAM-VS-ANPR-01",
            module="anpr",
            finding="records_compliant",
            score=0.0,
            confidence=0.90,
            plate="WB-XX-1234",
            plate_confidence=0.90,
            vehicle_category="heavy_trailer",
        ),
        ModuleSignal(
            pass_id="PASS-W1",
            site_id="vidyasagar-setu-approach-east",
            sensor_id="WIM-VS-LANE1-01",
            module="load",
            finding="load_normal",
            score=0.0,
            confidence=0.90,
        ),
        ModuleSignal(
            pass_id="PASS-W1",
            site_id="vidyasagar-setu-approach-east",
            sensor_id="CAM-VS-IR-01",
            module="thermal_wheel",
            finding="thermal_wheel_normal",
            score=0.0,
            confidence=0.90,
        ),
        ModuleSignal(
            pass_id="PASS-W1",
            site_id="vidyasagar-setu-approach-east",
            sensor_id="CAM-VS-IR-01",
            module="thermal_body",
            finding="thermal_body_normal",
            score=0.0,
            confidence=0.90,
        ),
        ModuleSignal(
            pass_id="PASS-W1",
            site_id="vidyasagar-setu-approach-east",
            sensor_id="CAM-VS-VIS-01",
            module="visual_wheel",
            finding="stub_visual_wheel_clear",
            score=0.0,
            confidence=0.90,
        ),
        ModuleSignal(
            pass_id="PASS-W1",
            site_id="vidyasagar-setu-approach-east",
            sensor_id="CAM-VS-VIS-01",
            module="visual_body",
            finding="stub_visual_body_clear",
            score=0.0,
            confidence=0.90,
        ),
    ]

    # Absent optional modules (smoke_flag, acoustic) MUST NOT add missing-signal penalty
    ev_no_opt = engine.assess_pass(
        pass_id="PASS-W1",
        site_id="vidyasagar-setu-approach-east",
        signals=pilot_signals,
    )
    assert ev_no_opt.missing_modules == []
    assert ev_no_opt.overall_confidence == 0.90
    weights_by_mod = {s.module: s.weight for s in ev_no_opt.signals}
    assert weights_by_mod == {
        "anpr": 0.20,
        "load": 0.25,
        "thermal_wheel": 0.20,
        "thermal_body": 0.15,
        "visual_wheel": 0.10,
        "visual_body": 0.10,
    }

    # Enabled optional modules use explicit 0.10 weights and extend recommendation text
    with_optional = pilot_signals + [
        ModuleSignal(
            pass_id="PASS-W2",
            site_id="vidyasagar-setu-approach-east",
            sensor_id="CAM-VS-SMK-01",
            module="smoke_flag",
            finding="visible_smoke_check_required",
            score=0.85,
            confidence=0.85,
        ),
        ModuleSignal(
            pass_id="PASS-W2",
            site_id="vidyasagar-setu-approach-east",
            sensor_id="MIC-VS-AC-01",
            module="acoustic",
            finding="acoustic_anomaly_detected",
            score=0.82,
            confidence=0.80,
        ),
    ]
    ev_with_opt = engine.assess_pass(
        pass_id="PASS-W2",
        site_id="vidyasagar-setu-approach-east",
        signals=with_optional,
    )
    opt_weights = {s.module: s.weight for s in ev_with_opt.signals}
    assert opt_weights["smoke_flag"] == 0.10
    assert opt_weights["acoustic"] == 0.10
    assert ev_with_opt.risk_level == "high"
    assert "emission check" in ev_with_opt.recommended_action
    assert "mechanical inspection" in ev_with_opt.recommended_action
    assert "violation" not in ev_with_opt.recommended_action.lower()

    # Unconfigured module must fail loudly with UnsupportedModuleError instead of silent 0.20 fallback
    with pytest.raises(UnsupportedModuleError, match="no explicit configured weight"):
        engine.assess_pass(
            pass_id="PASS-W3",
            site_id="vidyasagar-setu-approach-east",
            signals=pilot_signals
            + [
                ModuleSignal(
                    pass_id="PASS-W3",
                    site_id="vidyasagar-setu-approach-east",
                    sensor_id="CAM-WH-01",
                    module="wheel_vision",
                    finding="tyre_crack_detected",
                    score=0.5,
                    confidence=0.8,
                )
            ],
        )


def test_registry_falls_back_to_legacy_plate_weights_and_respects_enabled_flags(tmp_path, caplog) -> None:
    legacy_plate = tmp_path / "license_plate_yolov8.pt"
    legacy_plate.write_bytes(b"legacy-v8")
    smoke_weights = tmp_path / "smoke_yolo12s.pt"
    smoke_weights.write_bytes(b"smoke-v12")

    load_calls = []
    mock_model = _MockYOLOModel(_FakeBoxes([[5, 5, 80, 30]], [0.88], [0]))

    def fake_loader(path: str):
        load_calls.append(path)
        return mock_model

    settings = AppSettings(
        detector_family="yolo12",
        device="cpu",
        plate_model_path=str(tmp_path / "plate_yolo12s.pt"),  # missing on purpose
        vehicle_model_path=str(tmp_path / "missing_vehicle.pt"),
        smoke_model_path=str(smoke_weights),
        wheel_thermal_model_path=str(tmp_path / "missing_wheel.pt"),
        anpr_use_yolo=True,
        enable_smoke=False,  # disabled even though file exists
    )
    reg = ModelRegistry(settings=settings, yolo_loader=fake_loader)
    frame = np.zeros((100, 120, 3), dtype=np.uint8)

    with caplog.at_level(logging.WARNING):
        plate_boxes = reg.predict_boxes("plate", frame)
    assert len(plate_boxes) == 1
    assert load_calls == [str(legacy_plate)]
    assert "falling back to legacy weights" in caplog.text

    avail = reg.report_availability()
    assert avail["plate"].fallback_used is True
    assert avail["plate"].resolved_path == str(legacy_plate)
    assert avail["plate"].family_mismatch_warning is not None

    # Disabled slot must never load or predict even when weights exist on disk
    assert reg.is_available("smoke") is False
    assert reg.get_model("smoke") is None
    assert reg.predict_boxes("smoke", frame) == []
    assert len(load_calls) == 1

    # Disabling anpr_use_yolo prevents loading plate model too
    settings_no_anpr = AppSettings(
        plate_model_path=str(legacy_plate),
        anpr_use_yolo=False,
    )
    reg_no_anpr = ModelRegistry(settings=settings_no_anpr, yolo_loader=fake_loader)
    assert reg_no_anpr.is_available("plate") is False
    assert reg_no_anpr.predict_boxes("plate", frame) == []
    assert len(load_calls) == 1


def test_fast_plate_ocr_never_invents_confidence_and_reads_real_predictions() -> None:
    crop = np.zeros((32, 100, 3), dtype=np.uint8)

    # 1. Plain string/list without confidence must return low fallback (< min_plate_confidence)
    ocr_plain = FastPlateOCR()
    ocr_plain._recognizer = SimpleNamespace(run=lambda _c, return_confidence=True: ["WB01AB1234"])
    text1, conf1 = ocr_plain.read(crop)
    assert text1 == "WB01AB1234"
    assert conf1 < ANPRThresholds().min_plate_confidence
    assert conf1 == pytest.approx(0.25, abs=1e-4)

    # 2. PlatePrediction-style object with char_probs returns real minimum confidence
    ocr_pred = FastPlateOCR()
    pred_obj = SimpleNamespace(plate="WB01AB1234", char_probs=np.array([0.92, 0.90, 0.94, 0.88]))
    ocr_pred._recognizer = SimpleNamespace(run=lambda _c, return_confidence=True: [pred_obj])
    text2, conf2 = ocr_pred.read(crop)
    assert text2 == "WB01AB1234"
    assert conf2 == pytest.approx(0.88, abs=1e-4)

    # 3. One low-probability character (mean 0.912, min 0.45) must pull below min_plate_confidence
    low_char_pred = SimpleNamespace(
        plate="WB01AB1234",
        char_probs=np.array([0.98, 0.97, 0.45, 0.96, 0.99, 0.95, 0.94, 0.96, 0.97, 0.95]),
    )
    ocr_pred._recognizer = SimpleNamespace(run=lambda _c, return_confidence=True: [low_char_pred])
    text3, conf3 = ocr_pred.read(crop)
    assert text3 == "WB01AB1234"
    assert conf3 == pytest.approx(0.45, abs=1e-4)
    assert conf3 < ANPRThresholds().min_plate_confidence

    sig, prof = ANPRService(records_provider=MockVehicleRecordsProvider()).evaluate_plate_observation(
        pass_id="PASS-LOW-CHAR",
        site_id="vidyasagar-setu-approach-east",
        sensor_id="CAM-VS-ANPR-01",
        plate_text=text3,
        plate_confidence=conf3,
    )
    assert prof is None
    assert sig.plate == "UNREADABLE"
    assert sig.finding == "manual_plate_check"


def test_model_registry_catches_import_and_load_errors(tmp_path, caplog) -> None:
    plate_weights = tmp_path / "plate_yolo12s.pt"
    plate_weights.write_bytes(b"corrupt")
    frame = np.zeros((100, 120, 3), dtype=np.uint8)

    for exc_to_raise in (ImportError("No module named 'ultralytics'"), RuntimeError("corrupt weights")):
        calls = []

        def failing_loader(_path: str, exc=exc_to_raise):
            calls.append(_path)
            raise exc

        reg = ModelRegistry(
            settings=AppSettings(plate_model_path=str(plate_weights)),
            yolo_loader=failing_loader,
        )
        with caplog.at_level(logging.ERROR):
            assert reg.get_model("plate") is None
        assert str(exc_to_raise) in caplog.text
        assert reg.is_available("plate") is False
        assert reg.predict_boxes("plate", frame) == []
        # Broken loader must not be retried once marked unavailable
        assert len(calls) == 1

        avail = reg.report_availability()["plate"]
        assert avail.available is False
        assert avail.loaded is False
        assert str(exc_to_raise) in (avail.load_error or "")

        # ANPRService.screen_frame degrades cleanly to manual_plate_check
        anpr = ANPRService(
            records_provider=MockVehicleRecordsProvider(),
            yolo_wrapper=YOLODetectorWrapper(registry=reg),
        )
        sig, prof = anpr.screen_frame(
            pass_id="PASS-LOAD-ERR",
            site_id="vidyasagar-setu-approach-east",
            sensor_id="CAM-VS-ANPR-01",
            frame=frame,
        )
        assert prof is None
        assert sig.plate == "UNREADABLE"
        assert sig.finding == "manual_plate_check"


def test_easyocr_respects_krsip_device(monkeypatch) -> None:
    captured_gpu_flags = []

    class _FakeReader:
        def __init__(self, langs, gpu=True, verbose=False):
            captured_gpu_flags.append(gpu)

        def readtext(self, crop):
            return [([], "WB01AB1234", 0.89)]

    monkeypatch.setitem(sys.modules, "easyocr", SimpleNamespace(Reader=_FakeReader))

    crop = np.zeros((32, 100, 3), dtype=np.uint8)
    cpu_reader = EasyOCRReader(device="cpu")
    assert cpu_reader.use_gpu is False
    cpu_reader.read(crop)

    cuda_reader = EasyOCRReader(device="cuda:0")
    assert cuda_reader.use_gpu is True
    cuda_reader.read(crop)

    assert captured_gpu_flags == [False, True]


def test_older_config_missing_new_weights_uses_defaults() -> None:
    legacy_thresholds = RiskEngineThresholds(
        weights={"thermal": 0.40, "load": 0.35, "anpr_records": 0.25}
    )
    assert legacy_thresholds.weights["smoke_flag"] == 0.10
    assert legacy_thresholds.weights["acoustic"] == 0.10

    cfg = PilotSiteConfig()
    # Even if mutated directly after construction, .get() prevents KeyError
    cfg.thresholds.risk_engine.weights = {"thermal": 0.40, "load": 0.35, "anpr_records": 0.25}
    engine = RiskAssessmentEngine(site_config=cfg)
    ev = engine.assess_pass(
        pass_id="PASS-LEGACY-CFG",
        site_id="vidyasagar-setu-approach-east",
        signals=[
            ModuleSignal(
                pass_id="PASS-LEGACY-CFG",
                site_id="vidyasagar-setu-approach-east",
                sensor_id="CAM-VS-IR-01",
                module="thermal_wheel",
                finding="thermal_wheel_normal",
                score=0.0,
                confidence=0.9,
            )
        ],
    )
    assert ev.risk_level == "low"
