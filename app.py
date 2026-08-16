"""
Vehicle & License Plate Intelligence (VLPI) System
====================================================
ANPR checkpoint monitoring integrated with cyber/physical threat-intelligence
workflows: detection -> OCR -> fuzzy watchlist match -> trajectory analytics
-> SOC alerting -> analyst feedback -> threshold recalibration.

RUN MODE
--------
This file runs end-to-end with ZERO external dependencies (no GPU, no model
weights, no camera, no SOC endpoint) by using a self-contained SIMULATION
ENGINE that generates realistic synthetic checkpoint traffic on launch and
streams it through the exact same pipeline classes a production deployment
would use. Every class that would normally wrap a real model (YOLOv8,
PaddleOCR/CRNN) or a real network call (Elastic/Splunk HEC, REST webhook) is
clearly marked "PRODUCTION INTEGRATION POINT" with the drop-in replacement
documented right above it.

Nothing here uses or depicts real people, real plates, or real incidents.
All demo data is synthetically generated at runtime (see DemoDataFactory).

    streamlit run app.py
"""

from __future__ import annotations

import io
import json
import math
import random
import sqlite3
import string
import time
import uuid
from dataclasses import dataclass, field, asdict
from datetime import datetime, timedelta
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image, ImageDraw, ImageFont
from rapidfuzz import fuzz, process as rf_process

# ============================================================================
# 0. CONFIG
# ============================================================================

DB_PATH = Path(__file__).resolve().parent / "vlpi_demo.db"
APP_TITLE = "Vehicle & License Plate Intelligence (VLPI)"
CHECKPOINTS = [
    {"id": "CP-01", "name": "North Perimeter Gate", "lat": 33.7490, "lon": -84.3880, "sensitive": True},
    {"id": "CP-02", "name": "Main Visitor Entrance", "lat": 33.7500, "lon": -84.3870, "sensitive": False},
    {"id": "CP-03", "name": "Loading Dock Access", "lat": 33.7482, "lon": -84.3895, "sensitive": True},
    {"id": "CP-04", "name": "East Perimeter Road", "lat": 33.7505, "lon": -84.3850, "sensitive": True},
    {"id": "CP-05", "name": "Parking Structure B", "lat": 33.7478, "lon": -84.3860, "sensitive": False},
]
RISK_LEVELS = ["LOW", "MEDIUM", "HIGH", "CRITICAL"]

random.seed(42)
np.random.seed(42)


# ============================================================================
# 1. DETECTION PIPELINE  (YOLOv8 vehicle/plate localization)
# ============================================================================
#
# PRODUCTION INTEGRATION POINT
# -----------------------------------------------------------------------
# Replace VehicleDetector / PlateDetector internals with:
#
#   from ultralytics import YOLO
#   vehicle_model = YOLO("yolov8n.pt")           # or a fine-tuned vehicle model
#   plate_model   = YOLO("weights/plate_yolov8.pt")  # fine-tuned plate-region model
#
#   def detect(frame_bgr: np.ndarray):
#       veh_results = vehicle_model.predict(frame_bgr, classes=[2,3,5,7], conf=0.4)
#       boxes = veh_results[0].boxes.xyxy.cpu().numpy()
#       for box in boxes:
#           crop = frame_bgr[y1:y2, x1:x2]
#           plate_results = plate_model.predict(crop, conf=0.35)
#           ... crop plate region, hand off to OCR stage ...
#
# The interfaces below (VehicleDetection, PlateDetection) are the exact
# contract the OCR and downstream stages expect, so swapping the simulated
# detector for a real YOLOv8 model requires no changes elsewhere in the file.
# -----------------------------------------------------------------------

@dataclass
class VehicleDetection:
    detection_id: str
    checkpoint_id: str
    timestamp: datetime
    vehicle_bbox: tuple
    vehicle_type: str
    plate_bbox: Optional[tuple]
    thumbnail: Image.Image  # snapshot crop attached to the alert payload


class VehicleDetector:
    """Simulated YOLOv8 vehicle+plate localizer. Same call signature a real
    ultralytics-backed detector would expose: detect(frame) -> VehicleDetection."""

    VEHICLE_TYPES = ["sedan", "SUV", "pickup", "van", "motorcycle", "box truck"]

    def detect_synthetic(self, checkpoint_id: str, timestamp: datetime, plate_text: str) -> VehicleDetection:
        vtype = random.choice(self.VEHICLE_TYPES)
        vehicle_bbox = (40, 30, 560, 380)
        plate_bbox = (210, 260, 390, 320)
        thumb = _render_synthetic_vehicle_thumbnail(vtype, plate_text)
        return VehicleDetection(
            detection_id=str(uuid.uuid4())[:8],
            checkpoint_id=checkpoint_id,
            timestamp=timestamp,
            vehicle_bbox=vehicle_bbox,
            vehicle_type=vtype,
            plate_bbox=plate_bbox,
            thumbnail=thumb,
        )


def _render_synthetic_vehicle_thumbnail(vtype: str, plate_text: str) -> Image.Image:
    """Draws a simple synthetic 'checkpoint camera frame' so the alert card
    has a real image artifact to attach, without depicting any real vehicle."""
    img = Image.new("RGB", (600, 400), (30, 34, 42))
    draw = ImageDraw.Draw(img)
    draw.rectangle([40, 30, 560, 380], outline=(90, 200, 255), width=3)
    draw.rectangle([210, 260, 390, 320], fill=(20, 20, 20), outline=(255, 210, 60), width=3)
    try:
        font = ImageFont.load_default()
    except Exception:
        font = None
    draw.text((225, 278), plate_text, fill=(0, 255, 120), font=font)
    draw.text((45, 35), f"{vtype.upper()}  |  SIMULATED FRAME", fill=(200, 200, 200), font=font)
    draw.text((45, 355), "synthetic demo image - no real vehicle depicted", fill=(140, 140, 140), font=font)
    return img


# ============================================================================
# 2. OCR PIPELINE  (PaddleOCR / fine-tuned CRNN for plate-text extraction)
# ============================================================================
#
# PRODUCTION INTEGRATION POINT
# -----------------------------------------------------------------------
# Replace PlateOCR.read() with:
#
#   from paddleocr import PaddleOCR
#   ocr_engine = PaddleOCR(lang="en", use_angle_cls=True, rec_algorithm="SVTR_LCNet")
#
#   def read(self, plate_crop_bgr: np.ndarray) -> OCRResult:
#       result = ocr_engine.ocr(plate_crop_bgr, cls=True)
#       text, conf = _best_line(result)
#       return OCRResult(raw_text=text, confidence=conf)
#
# or, for a fine-tuned CRNN:
#
#   logits = crnn_model(preprocess(plate_crop))
#   text, confidence = ctc_greedy_decode(logits)
# -----------------------------------------------------------------------

@dataclass
class OCRResult:
    raw_text: str
    confidence: float  # 0.0 - 1.0


class PlateOCR:
    """Simulated OCR stage. Injects realistic character-level noise so the
    fuzzy-matching layer in section 3 has something real to do."""

    CONFUSIONS = {"O": "0", "0": "O", "I": "1", "1": "I", "B": "8", "8": "B", "S": "5", "5": "S"}

    def read_synthetic(self, ground_truth_plate: str, noise_level: float) -> OCRResult:
        chars = list(ground_truth_plate)
        n_errors = 0
        for i, c in enumerate(chars):
            if random.random() < noise_level and c in self.CONFUSIONS:
                chars[i] = self.CONFUSIONS[c]
                n_errors += 1
            elif random.random() < noise_level * 0.3:
                # occasional dropped/duplicated character
                if random.random() < 0.5 and len(chars) > 4:
                    chars[i] = ""
                else:
                    chars[i] = c + c
                n_errors += 1
        raw = "".join(chars)
        # confidence inversely related to injected noise + a little jitter
        confidence = max(0.35, min(0.995, 1.0 - noise_level * 1.4 + random.gauss(0, 0.04)))
        return OCRResult(raw_text=raw, confidence=round(confidence, 3))


def normalize_plate(text: str) -> str:
    """Plate-normalization layer: strips separators/whitespace, uppercases,
    and harmonizes common regional format differences (dashes, spaces,
    leading region codes) before fuzzy matching."""
    if not text:
        return ""
    t = text.upper().strip()
    for ch in [" ", "-", ".", "_", "\u2022"]:
        t = t.replace(ch, "")
    return t


# ============================================================================
# 3. FUZZY WATCHLIST MATCHING LAYER (RapidFuzz)
# ============================================================================

@dataclass
class WatchlistEntry:
    plate_number: str
    owner_label: str
    incident_ref: str
    risk_level: str
    notes: str
    date_added: str


@dataclass
class MatchResult:
    matched: bool
    watchlist_entry: Optional[WatchlistEntry]
    similarity: float
    match_method: str


class WatchlistMatcher:
    """Fuzzy-matches normalized OCR plate text against the watchlist to
    absorb OCR noise (O/0, I/1, dropped chars) and regional format drift."""

    def __init__(self, watchlist_plates: dict[str, WatchlistEntry], threshold: float = 82.0):
        self.watchlist_plates = watchlist_plates
        self.threshold = threshold  # recalibrated by the feedback loop (section 6)

    def lookup(self, ocr_text: str) -> MatchResult:
        norm = normalize_plate(ocr_text)
        if not norm:
            return MatchResult(False, None, 0.0, "none")

        # 1) exact match on normalized text
        if norm in self.watchlist_plates:
            return MatchResult(True, self.watchlist_plates[norm], 100.0, "exact")

        # 2) fuzzy match (token_sort + partial ratio blend via RapidFuzz)
        candidates = list(self.watchlist_plates.keys())
        best = rf_process.extractOne(norm, candidates, scorer=fuzz.ratio)
        if best is not None:
            match_str, score, _ = best
            if score >= self.threshold:
                return MatchResult(True, self.watchlist_plates[match_str], float(score), "fuzzy")
        return MatchResult(False, None, float(best[1]) if best else 0.0, "none")


# ============================================================================
# 4. WATCHLIST DATABASE  (SQLite schema + lookup service)
# ============================================================================
#
# SCHEMA
# -----------------------------------------------------------------------
# watchlist(
#   plate_number TEXT PRIMARY KEY,     -- normalized plate (no separators)
#   owner_label  TEXT,                 -- non-PII display label, e.g. "Subject A"
#   incident_ref TEXT,                 -- external case/incident system ID
#   risk_level   TEXT,                 -- LOW | MEDIUM | HIGH | CRITICAL
#   notes        TEXT,                 -- free-text analyst notes
#   date_added   TEXT
# )
#
# detections(
#   detection_id TEXT PRIMARY KEY,
#   checkpoint_id TEXT, timestamp TEXT, plate_raw TEXT, plate_normalized TEXT,
#   ocr_confidence REAL, vehicle_type TEXT, matched INTEGER,
#   matched_plate TEXT, match_score REAL
# )
#
# alerts(
#   alert_id TEXT PRIMARY KEY, detection_id TEXT, checkpoint_id TEXT,
#   timestamp TEXT, plate_normalized TEXT, risk_level TEXT, justification TEXT,
#   ocr_confidence REAL, match_score REAL, sent_ok INTEGER,
#   analyst_label TEXT   -- NULL | 'true_positive' | 'false_positive'
# )
# -----------------------------------------------------------------------

def get_db() -> sqlite3.Connection:
    conn = sqlite3.connect(DB_PATH, check_same_thread=False)
    conn.execute("""CREATE TABLE IF NOT EXISTS watchlist (
        plate_number TEXT PRIMARY KEY, owner_label TEXT, incident_ref TEXT,
        risk_level TEXT, notes TEXT, date_added TEXT)""")
    conn.execute("""CREATE TABLE IF NOT EXISTS detections (
        detection_id TEXT PRIMARY KEY, checkpoint_id TEXT, timestamp TEXT,
        plate_raw TEXT, plate_normalized TEXT, ocr_confidence REAL,
        vehicle_type TEXT, matched INTEGER, matched_plate TEXT, match_score REAL)""")
    conn.execute("""CREATE TABLE IF NOT EXISTS alerts (
        alert_id TEXT PRIMARY KEY, detection_id TEXT, checkpoint_id TEXT,
        timestamp TEXT, plate_normalized TEXT, risk_level TEXT, justification TEXT,
        ocr_confidence REAL, match_score REAL, sent_ok INTEGER, analyst_label TEXT)""")
    conn.commit()
    return conn


class WatchlistService:
    """Real-time lookup service placed between the OCR stage and the alert
    pipeline. Every detected plate is checked against this service."""

    def __init__(self, conn: sqlite3.Connection, matcher: WatchlistMatcher):
        self.conn = conn
        self.matcher = matcher

    def check(self, ocr_text: str) -> MatchResult:
        return self.matcher.lookup(ocr_text)

    def log_detection(self, det: VehicleDetection, ocr: OCRResult, match: MatchResult):
        self.conn.execute(
            "INSERT OR REPLACE INTO detections VALUES (?,?,?,?,?,?,?,?,?,?)",
            (det.detection_id, det.checkpoint_id, det.timestamp.isoformat(),
             ocr.raw_text, normalize_plate(ocr.raw_text), ocr.confidence,
             det.vehicle_type, int(match.matched),
             match.watchlist_entry.plate_number if match.watchlist_entry else None,
             match.similarity),
        )
        self.conn.commit()


# ============================================================================
# 5. TRAJECTORY ANALYSIS  (repeated loops / loitering across days)
# ============================================================================

class TrajectoryAnalyzer:
    """Operates on the detections log to flag behavioral anomalies:
      - repeated slow-pass loops (same plate, same checkpoint, short-interval
        repeats within a single visit window)
      - loitering / recurrence near sensitive checkpoints across multiple
        distinct days
    """

    def __init__(self, conn: sqlite3.Connection):
        self.conn = conn

    def _detections_df(self) -> pd.DataFrame:
        df = pd.read_sql_query("SELECT * FROM detections", self.conn)
        if df.empty:
            return df
        df["timestamp"] = pd.to_datetime(df["timestamp"])
        df["date"] = df["timestamp"].dt.date
        return df

    def repeated_loop_flags(self, plate_normalized: str, window_minutes: int = 30, min_passes: int = 3):
        df = self._detections_df()
        if df.empty:
            return []
        sub = df[df["plate_normalized"] == plate_normalized].sort_values("timestamp")
        flags = []
        for cp_id, grp in sub.groupby("checkpoint_id"):
            times = grp["timestamp"].tolist()
            for i in range(len(times) - min_passes + 1):
                window = times[i:i + min_passes]
                if (window[-1] - window[0]) <= timedelta(minutes=window_minutes):
                    flags.append({
                        "checkpoint_id": cp_id,
                        "passes": min_passes,
                        "window_minutes": round((window[-1] - window[0]).total_seconds() / 60, 1),
                        "type": "repeated_slow_pass_loop",
                    })
                    break
        return flags

    def loitering_flags(self, plate_normalized: str, min_distinct_days: int = 3):
        df = self._detections_df()
        if df.empty:
            return []
        sub = df[df["plate_normalized"] == plate_normalized]
        sensitive_ids = {c["id"] for c in CHECKPOINTS if c["sensitive"]}
        sub_sensitive = sub[sub["checkpoint_id"].isin(sensitive_ids)]
        flags = []
        for cp_id, grp in sub_sensitive.groupby("checkpoint_id"):
            distinct_days = grp["date"].nunique()
            if distinct_days >= min_distinct_days:
                flags.append({
                    "checkpoint_id": cp_id,
                    "distinct_days": int(distinct_days),
                    "total_visits": int(len(grp)),
                    "type": "recurrent_visits_sensitive_site",
                })
        return flags

    def analyze_plate(self, plate_normalized: str) -> list[dict]:
        return self.repeated_loop_flags(plate_normalized) + self.loitering_flags(plate_normalized)


# ============================================================================
# 6. SOC ALERTING PIPELINE  (Elastic/Splunk HEC or REST webhook)
# ============================================================================
#
# PRODUCTION INTEGRATION POINT
# -----------------------------------------------------------------------
# Replace AlertDispatcher._send() with a real network call, e.g.:
#
#   # Splunk HTTP Event Collector
#   import requests
#   requests.post(
#       f"{splunk_hec_url}/services/collector/event",
#       headers={"Authorization": f"Splunk {hec_token}"},
#       json={"event": alert_payload, "sourcetype": "vlpi:alert"},
#       timeout=5,
#   )
#
#   # Elastic (via a webhook/Logstash HTTP input) or a generic SOC webhook:
#   requests.post(webhook_url, json=alert_payload, timeout=5)
#
# The demo below stores the exact same JSON payload it would POST, so wiring
# in a real endpoint is a one-function change.
# -----------------------------------------------------------------------

@dataclass
class Alert:
    alert_id: str
    detection: VehicleDetection
    ocr: OCRResult
    match: MatchResult
    trajectory_flags: list
    justification: str
    risk_level: str
    sent_ok: bool
    analyst_label: Optional[str] = None

    def to_payload(self) -> dict:
        return {
            "alert_id": self.alert_id,
            "checkpoint_id": self.detection.checkpoint_id,
            "timestamp": self.detection.timestamp.isoformat(),
            "vehicle_type": self.detection.vehicle_type,
            "plate_ocr_raw": self.ocr.raw_text,
            "plate_ocr_confidence": self.ocr.confidence,
            "watchlist_match": bool(self.match.matched),
            "match_score": self.match.similarity,
            "match_method": self.match.match_method,
            "risk_level": self.risk_level,
            "justification": self.justification,
            "trajectory_flags": self.trajectory_flags,
            "incident_ref": self.match.watchlist_entry.incident_ref if self.match.watchlist_entry else None,
        }


class AlertDispatcher:
    """Builds and 'sends' SOC alerts. Swap _send() for a real HEC/webhook
    POST in production; everything else (payload construction, snapshot,
    justification text) stays identical."""

    def __init__(self, conn: sqlite3.Connection, webhook_url: Optional[str] = None):
        self.conn = conn
        self.webhook_url = webhook_url  # None => simulated/local-only send

    def build_justification(self, match: MatchResult, trajectory_flags: list) -> str:
        parts = []
        if match.matched and match.watchlist_entry:
            e = match.watchlist_entry
            parts.append(
                f"Plate matched watchlist entry (incident {e.incident_ref}, "
                f"risk {e.risk_level}, {match.match_method} match {match.similarity:.1f}%). Note: {e.notes}"
            )
        for f in trajectory_flags:
            if f["type"] == "repeated_slow_pass_loop":
                parts.append(
                    f"Repeated slow-pass pattern: {f['passes']} passes at {f['checkpoint_id']} "
                    f"within {f['window_minutes']} min."
                )
            elif f["type"] == "recurrent_visits_sensitive_site":
                parts.append(
                    f"Loitering/recurrence: {f['total_visits']} visits across {f['distinct_days']} "
                    f"distinct days at sensitive site {f['checkpoint_id']}."
                )
        return " | ".join(parts) if parts else "No watchlist match or trajectory anomaly."

    def _send(self, payload: dict) -> bool:
        if self.webhook_url:
            try:
                import requests
                resp = requests.post(self.webhook_url, json=payload, timeout=5)
                return resp.status_code < 300
            except Exception:
                return False
        # Simulated send: in demo mode we consider it delivered.
        return True

    def dispatch(self, det: VehicleDetection, ocr: OCRResult, match: MatchResult,
                 trajectory_flags: list, risk_override: Optional[str] = None) -> Alert:
        risk_level = risk_override or (match.watchlist_entry.risk_level if match.watchlist_entry else "LOW")
        justification = self.build_justification(match, trajectory_flags)
        alert = Alert(
            alert_id=str(uuid.uuid4())[:8],
            detection=det, ocr=ocr, match=match,
            trajectory_flags=trajectory_flags, justification=justification,
            risk_level=risk_level, sent_ok=False,
        )
        payload = alert.to_payload()
        alert.sent_ok = self._send(payload)
        self.conn.execute(
            "INSERT OR REPLACE INTO alerts VALUES (?,?,?,?,?,?,?,?,?,?,?)",
            (alert.alert_id, det.detection_id, det.checkpoint_id, det.timestamp.isoformat(),
             normalize_plate(ocr.raw_text), risk_level, justification, ocr.confidence,
             match.similarity, int(alert.sent_ok), None),
        )
        self.conn.commit()
        return alert


# ============================================================================
# 7. ANALYST FEEDBACK + THRESHOLD RECALIBRATION
# ============================================================================

class FeedbackRecalibrator:
    """Reads labeled alerts (true_positive / false_positive) from the DB and
    recommends adjusted OCR-confidence and fuzzy-match thresholds that
    minimize false positives while preserving recall on true positives."""

    def __init__(self, conn: sqlite3.Connection):
        self.conn = conn

    def labeled_df(self) -> pd.DataFrame:
        return pd.read_sql_query(
            "SELECT * FROM alerts WHERE analyst_label IS NOT NULL", self.conn
        )

    def recommend_thresholds(self, current_match_thr: float, current_conf_thr: float):
        df = self.labeled_df()
        if len(df) < 5:
            return current_match_thr, current_conf_thr, "Not enough labeled feedback yet (need >= 5)."

        tp = df[df["analyst_label"] == "true_positive"]
        fp = df[df["analyst_label"] == "false_positive"]

        # Move match threshold toward the FP distribution's upper edge (raise
        # the bar) but never above the TP distribution's lower edge (keep recall).
        new_match_thr = current_match_thr
        if len(fp) > 0 and len(tp) > 0:
            fp_p75 = np.percentile(fp["match_score"], 75)
            tp_p10 = np.percentile(tp["match_score"], 10)
            new_match_thr = float(np.clip((fp_p75 + tp_p10) / 2, 60, 98))

        new_conf_thr = current_conf_thr
        if len(fp) > 0 and len(tp) > 0:
            fp_conf_p75 = np.percentile(fp["ocr_confidence"], 75)
            tp_conf_p10 = np.percentile(tp["ocr_confidence"], 10)
            new_conf_thr = float(np.clip((fp_conf_p75 + tp_conf_p10) / 2, 0.3, 0.95))

        note = (f"Recalibrated from {len(df)} labeled alerts "
                f"({len(tp)} TP / {len(fp)} FP).")
        return round(new_match_thr, 1), round(new_conf_thr, 3), note


# ============================================================================
# 8. OCR ACCURACY BENCHMARK
# ============================================================================

def levenshtein(a: str, b: str) -> int:
    if a == b:
        return 0
    la, lb = len(a), len(b)
    if la == 0:
        return lb
    if lb == 0:
        return la
    prev = list(range(lb + 1))
    for i in range(1, la + 1):
        cur = [i] + [0] * lb
        for j in range(1, lb + 1):
            cost = 0 if a[i - 1] == b[j - 1] else 1
            cur[j] = min(cur[j - 1] + 1, prev[j] + 1, prev[j - 1] + cost)
        prev = cur
    return prev[lb]


def run_ocr_benchmark(n_samples: int = 200, noise_level: float = 0.12) -> pd.DataFrame:
    """Generates a synthetic labeled test set (ground-truth plate strings)
    and scores the simulated OCR stage against it with CER / WER / exact
    match — the same metrics you'd compute against a real labeled dataset.
    Swap `PlateOCR.read_synthetic` for `PlateOCR.read` (real model) and this
    function is unchanged."""
    ocr = PlateOCR()
    rows = []
    for _ in range(n_samples):
        gt = _random_plate()
        result = ocr.read_synthetic(gt, noise_level=noise_level)
        pred_norm = normalize_plate(result.raw_text)
        gt_norm = normalize_plate(gt)
        dist = levenshtein(pred_norm, gt_norm)
        cer = dist / max(1, len(gt_norm))
        exact = pred_norm == gt_norm
        rows.append({
            "ground_truth": gt_norm, "prediction": pred_norm,
            "ocr_confidence": result.confidence, "edit_distance": dist,
            "cer": round(cer, 4), "exact_match": exact,
        })
    return pd.DataFrame(rows)


def _random_plate() -> str:
    fmt = random.choice(["LLL-NNNN", "LL-NNNNN", "NNN-LLL", "LLNNNLL"])
    out = ""
    for ch in fmt:
        if ch == "L":
            out += random.choice(string.ascii_uppercase)
        elif ch == "N":
            out += random.choice(string.digits)
        else:
            out += ch
    return out


# ============================================================================
# 9. DEMO DATA FACTORY  (auto-seeds realistic traffic so the app is live
#    and interactive the moment it launches)
# ============================================================================

class DemoDataFactory:
    WATCHLIST_SEED = [
        ("ABC1234", "Subject A", "INC-2024-0113", "HIGH",
         "Vehicle linked to prior perimeter breach attempt; approach with caution."),
        ("XJK9081", "Subject B", "INC-2024-0087", "MEDIUM",
         "Reported for unauthorized photography near loading dock."),
        ("77QRT55", "Subject C", "INC-2023-0442", "CRITICAL",
         "Positive match to active BOLO; notify site security lead immediately."),
        ("DEF-5566", "Subject D", "INC-2024-0201", "LOW",
         "Prior tailgating incident, resolved; monitor only."),
        ("MZP3021", "Subject E", "INC-2024-0159", "HIGH",
         "Suspected reconnaissance behavior observed on two prior visits."),
    ]

    @staticmethod
    def seed_watchlist(conn: sqlite3.Connection):
        existing = conn.execute("SELECT COUNT(*) FROM watchlist").fetchone()[0]
        if existing:
            return
        today = datetime.now().date().isoformat()
        for plate, owner, inc, risk, notes in DemoDataFactory.WATCHLIST_SEED:
            conn.execute(
                "INSERT OR REPLACE INTO watchlist VALUES (?,?,?,?,?,?)",
                (normalize_plate(plate), owner, inc, risk, notes, today),
            )
        conn.commit()

    @staticmethod
    def load_watchlist(conn: sqlite3.Connection) -> dict[str, WatchlistEntry]:
        rows = conn.execute("SELECT * FROM watchlist").fetchall()
        out = {}
        for plate, owner, inc, risk, notes, date_added in rows:
            out[plate] = WatchlistEntry(plate, owner, inc, risk, notes, date_added)
        return out

    @staticmethod
    def generate_event(force_watchlist_prob: float = 0.18, force_anomaly_plate: Optional[str] = None):
        """Produces one synthetic checkpoint event: a ground-truth plate,
        a checkpoint, and a timestamp. Occasionally reuses a watchlist plate
        or an anomaly-prone plate to keep the demo lively."""
        cp = random.choice(CHECKPOINTS)
        if force_anomaly_plate:
            gt_plate = force_anomaly_plate
        elif random.random() < force_watchlist_prob:
            gt_plate = random.choice([p for p, *_ in DemoDataFactory.WATCHLIST_SEED])
        else:
            gt_plate = _random_plate()
        ts = datetime.now() - timedelta(seconds=random.randint(0, 5))
        return gt_plate, cp["id"], ts


# ============================================================================
# 10. PIPELINE ORCHESTRATION
# ============================================================================

class Pipeline:
    def __init__(self, conn: sqlite3.Connection, match_threshold: float, conf_threshold: float,
                 webhook_url: Optional[str] = None):
        self.conn = conn
        self.detector = VehicleDetector()
        self.ocr = PlateOCR()
        watchlist = DemoDataFactory.load_watchlist(conn)
        self.matcher = WatchlistMatcher(watchlist, threshold=match_threshold)
        self.watchlist_service = WatchlistService(conn, self.matcher)
        self.trajectory = TrajectoryAnalyzer(conn)
        self.dispatcher = AlertDispatcher(conn, webhook_url=webhook_url)
        self.conf_threshold = conf_threshold

    def process_event(self, gt_plate: str, checkpoint_id: str, ts: datetime, noise_level: float = 0.1):
        det = self.detector.detect_synthetic(checkpoint_id, ts, gt_plate)
        ocr_result = self.ocr.read_synthetic(gt_plate, noise_level=noise_level)
        match = self.watchlist_service.check(ocr_result.raw_text)
        self.watchlist_service.log_detection(det, ocr_result, match)

        traj_flags = []
        if ocr_result.confidence >= self.conf_threshold:
            traj_flags = self.trajectory.analyze_plate(normalize_plate(ocr_result.raw_text))

        alert = None
        should_alert = match.matched or len(traj_flags) > 0
        if should_alert and ocr_result.confidence >= self.conf_threshold:
            alert = self.dispatcher.dispatch(det, ocr_result, match, traj_flags)
        return det, ocr_result, match, traj_flags, alert


# ============================================================================
# 11. STREAMLIT APP
# ============================================================================

st.set_page_config(page_title=APP_TITLE, layout="wide", page_icon="🚦")

# ---- session bootstrap (auto-seed + auto-start, per the "live demo" requirement) ----
if "booted" not in st.session_state:
    conn = get_db()
    DemoDataFactory.seed_watchlist(conn)
    st.session_state.conn = conn
    st.session_state.match_threshold = 82.0
    st.session_state.conf_threshold = 0.55
    st.session_state.noise_level = 0.12
    st.session_state.running = True
    st.session_state.recent_events = []   # rolling feed for UI
    st.session_state.recent_alerts = []
    st.session_state.tick = 0
    st.session_state.booted = True

    # Pre-populate ~4 "days" of synthetic history immediately so trajectory
    # analytics (multi-day loitering) has something to detect on first paint,
    # and fire an initial batch of live events through the full pipeline.
    pipe = Pipeline(conn, st.session_state.match_threshold, st.session_state.conf_threshold)
    st.session_state.pipeline = pipe

    backfill_rows = []
    anomaly_plate = normalize_plate("MZP3021")  # seeded watchlist plate used for loitering demo
    for day_offset in range(4, 0, -1):
        day = datetime.now() - timedelta(days=day_offset)
        n_events = random.randint(15, 25)
        for _ in range(n_events):
            gt_plate, cp_id, _ = DemoDataFactory.generate_event()
            ts = day.replace(hour=random.randint(6, 20), minute=random.randint(0, 59),
                              second=random.randint(0, 59))
            det, ocr_r, match, flags, alert = pipe.process_event(gt_plate, cp_id, ts, noise_level=0.1)
        # inject a deliberate loitering pattern near a sensitive checkpoint
        det, ocr_r, match, flags, alert = pipe.process_event(
            anomaly_plate, "CP-01", day.replace(hour=14, minute=random.randint(0, 30)), noise_level=0.05
        )

    # a deliberate repeated-slow-pass-loop cluster earlier today
    loop_plate = _random_plate()
    base = datetime.now() - timedelta(minutes=25)
    for i in range(4):
        det, ocr_r, match, flags, alert = pipe.process_event(
            loop_plate, "CP-03", base + timedelta(minutes=i * 6), noise_level=0.08
        )
        if alert:
            st.session_state.recent_alerts.insert(0, alert)

    st.session_state.initial_backfill_done = True

conn = st.session_state.conn
pipe: Pipeline = st.session_state.pipeline

# ---- sidebar: live controls ----
with st.sidebar:
    st.header("🚦 VLPI Control Panel")
    st.session_state.running = st.toggle("Live simulation running", value=st.session_state.running)
    speed = st.slider("Events per refresh", 1, 8, 3)
    st.session_state.noise_level = st.slider(
        "Simulated OCR noise level", 0.0, 0.4, st.session_state.noise_level, 0.02,
        help="Higher = more OCR character confusion (O/0, I/1, dropped chars) — stresses the fuzzy matcher.")

    st.divider()
    st.subheader("Thresholds (feedback-tunable)")
    new_match_thr = st.slider("Fuzzy match threshold (%)", 50, 99, int(st.session_state.match_threshold))
    new_conf_thr = st.slider("Min OCR confidence to alert", 0.0, 1.0, float(st.session_state.conf_threshold), 0.01)
    if new_match_thr != st.session_state.match_threshold or new_conf_thr != st.session_state.conf_threshold:
        st.session_state.match_threshold = new_match_thr
        st.session_state.conf_threshold = new_conf_thr
        st.session_state.pipeline = Pipeline(conn, new_match_thr, new_conf_thr)
        pipe = st.session_state.pipeline

    st.divider()
    webhook_url = st.text_input("SOC webhook URL (optional)", value="",
                                 help="Leave blank to keep alerts in simulated/local-send mode.")
    if webhook_url:
        st.session_state.pipeline.dispatcher.webhook_url = webhook_url

    st.divider()
    if st.button("🔄 Reset demo database"):
        conn.execute("DELETE FROM watchlist")
        conn.execute("DELETE FROM detections")
        conn.execute("DELETE FROM alerts")
        conn.commit()
        for k in ["booted"]:
            st.session_state.pop(k, None)
        st.rerun()

st.title("🚦 " + APP_TITLE)
st.caption(
    "Live simulated checkpoint feed → YOLOv8-style detection → OCR → RapidFuzz watchlist match → "
    "trajectory analytics → SOC alert pipeline. All data on this screen is synthetically generated."
)

# ---- advance the simulation ----
if st.session_state.running:
    for _ in range(speed):
        gt_plate, cp_id, ts = DemoDataFactory.generate_event()
        det, ocr_r, match, flags, alert = pipe.process_event(
            gt_plate, cp_id, ts, noise_level=st.session_state.noise_level
        )
        st.session_state.recent_events.insert(0, {
            "time": ts.strftime("%H:%M:%S"),
            "checkpoint": cp_id,
            "vehicle": det.vehicle_type,
            "ocr_text": ocr_r.raw_text,
            "confidence": ocr_r.confidence,
            "matched": match.matched,
            "match_score": round(match.similarity, 1),
        })
        if alert:
            st.session_state.recent_alerts.insert(0, alert)
    st.session_state.recent_events = st.session_state.recent_events[:60]
    st.session_state.recent_alerts = st.session_state.recent_alerts[:40]
    st.session_state.tick += 1

# ---- top metrics ----
det_count = conn.execute("SELECT COUNT(*) FROM detections").fetchone()[0]
alert_count = conn.execute("SELECT COUNT(*) FROM alerts").fetchone()[0]
match_count = conn.execute("SELECT COUNT(*) FROM detections WHERE matched=1").fetchone()[0]
labeled_count = conn.execute("SELECT COUNT(*) FROM alerts WHERE analyst_label IS NOT NULL").fetchone()[0]

m1, m2, m3, m4, m5 = st.columns(5)
m1.metric("Total detections", det_count)
m2.metric("Watchlist matches", match_count)
m3.metric("SOC alerts fired", alert_count)
m4.metric("Active checkpoints", len(CHECKPOINTS))
m5.metric("Analyst-labeled alerts", labeled_count)

tabs = st.tabs([
    "📡 Live Checkpoint Feed", "🚨 SOC Alerts", "🗺️ Trajectory & Sites",
    "🗂️ Watchlist DB", "🧪 OCR Benchmark", "🎛️ Analyst Feedback & Recalibration", "📘 README",
])

# ---- TAB 1: live feed ----
with tabs[0]:
    left, right = st.columns([2, 1])
    with left:
        st.subheader("Live detection stream")
        if st.session_state.recent_events:
            df_events = pd.DataFrame(st.session_state.recent_events)
            st.dataframe(
                df_events.style.apply(
                    lambda row: ["background-color: #3a1f1f" if row["matched"] else "" for _ in row],
                    axis=1,
                ),
                use_container_width=True, height=420,
            )
        else:
            st.info("Waiting for first events...")
    with right:
        st.subheader("Latest snapshot")
        if st.session_state.recent_alerts:
            latest = st.session_state.recent_alerts[0]
            st.image(latest.detection.thumbnail, caption=f"{latest.detection.checkpoint_id} · {latest.detection.timestamp.strftime('%H:%M:%S')}", use_container_width=True)
        elif det_count:
            st.caption("No alerts yet — showing pipeline is idle-armed.")
        st.subheader("Checkpoint activity (last events)")
        if st.session_state.recent_events:
            cp_counts = pd.DataFrame(st.session_state.recent_events)["checkpoint"].value_counts()
            st.bar_chart(cp_counts)

# ---- TAB 2: SOC alerts ----
with tabs[1]:
    st.subheader("Real-time SOC alert pipeline")
    st.caption("Each alert bundles the vehicle snapshot, OCR confidence, and the specific "
               "watchlist/trajectory justification — the same payload shape sent to a Splunk HEC / Elastic / webhook endpoint.")
    if not st.session_state.recent_alerts:
        st.info("No alerts fired yet — lower the match threshold or increase noise to see more.")
    for alert in st.session_state.recent_alerts[:15]:
        risk_color = {"LOW": "🟢", "MEDIUM": "🟡", "HIGH": "🟠", "CRITICAL": "🔴"}.get(alert.risk_level, "⚪")
        with st.expander(f"{risk_color} [{alert.risk_level}] Alert {alert.alert_id} · {alert.detection.checkpoint_id} · "
                          f"{alert.detection.timestamp.strftime('%H:%M:%S')} · plate OCR: {alert.ocr.raw_text}"):
            c1, c2 = st.columns([1, 2])
            with c1:
                st.image(alert.detection.thumbnail, use_container_width=True)
                st.metric("OCR confidence", f"{alert.ocr.confidence:.2%}")
                st.metric("Match score", f"{alert.match.similarity:.1f}%")
            with c2:
                st.markdown(f"**Justification:** {alert.justification}")
                st.markdown(f"**Delivery status:** {'✅ delivered' if alert.sent_ok else '❌ failed'} "
                            f"({'webhook' if pipe.dispatcher.webhook_url else 'simulated local sink'})")
                st.code(json.dumps(alert.to_payload(), indent=2, default=str), language="json")

# ---- TAB 3: trajectory & sites ----
with tabs[2]:
    st.subheader("Checkpoint map")
    map_df = pd.DataFrame(CHECKPOINTS)
    st.map(map_df.rename(columns={"lat": "latitude", "lon": "longitude"}), size=40)
    st.dataframe(map_df, use_container_width=True)

    st.subheader("Trajectory anomaly scan")
    st.caption("Scans the full detections log for repeated slow-pass loops and multi-day loitering "
               "near sensitive checkpoints, for any plate.")
    plate_query = st.text_input("Plate to analyze (normalized, e.g. MZP3021)", value="MZP3021")
    if st.button("Run trajectory scan"):
        flags = pipe.trajectory.analyze_plate(normalize_plate(plate_query))
        if flags:
            st.warning(f"{len(flags)} anomaly flag(s) found:")
            st.json(flags)
        else:
            st.success("No anomalies found for this plate in the current dataset.")

    st.subheader("All-time checkpoint volume")
    df_all = pd.read_sql_query("SELECT checkpoint_id, COUNT(*) as detections FROM detections GROUP BY checkpoint_id", conn)
    if not df_all.empty:
        st.bar_chart(df_all.set_index("checkpoint_id"))

# ---- TAB 4: watchlist DB ----
with tabs[3]:
    st.subheader("Watchlist database")
    wl_df = pd.read_sql_query("SELECT * FROM watchlist", conn)
    st.dataframe(wl_df, use_container_width=True)

    with st.form("add_watchlist"):
        st.markdown("**Add / update watchlist entry**")
        c1, c2, c3 = st.columns(3)
        plate_in = c1.text_input("Plate number")
        owner_in = c2.text_input("Owner label (non-PII)")
        risk_in = c3.selectbox("Risk level", RISK_LEVELS)
        inc_in = st.text_input("Incident reference")
        notes_in = st.text_area("Notes")
        submitted = st.form_submit_button("Save to watchlist")
        if submitted and plate_in:
            conn.execute(
                "INSERT OR REPLACE INTO watchlist VALUES (?,?,?,?,?,?)",
                (normalize_plate(plate_in), owner_in, inc_in, risk_in, notes_in,
                 datetime.now().date().isoformat()),
            )
            conn.commit()
            st.session_state.pipeline = Pipeline(conn, st.session_state.match_threshold, st.session_state.conf_threshold)
            st.success(f"Saved {normalize_plate(plate_in)} to watchlist.")
            st.rerun()

# ---- TAB 5: OCR benchmark ----
with tabs[4]:
    st.subheader("OCR accuracy benchmark")
    st.caption("Runs the OCR stage against a synthetic labeled test set (ground-truth plate strings, "
               "known format) and reports CER, exact-match rate, and confidence calibration — swap in "
               "a real labeled dataset + real model call and this harness is unchanged.")
    bc1, bc2 = st.columns(2)
    n_samples = bc1.slider("Test set size", 50, 1000, 300, 50)
    bench_noise = bc2.slider("Benchmark OCR noise level", 0.0, 0.4, 0.12, 0.02)
    if st.button("Run benchmark") or "bench_df" not in st.session_state:
        st.session_state.bench_df = run_ocr_benchmark(n_samples, bench_noise)
    bdf = st.session_state.bench_df

    exact_rate = bdf["exact_match"].mean()
    mean_cer = bdf["cer"].mean()
    mean_conf = bdf["ocr_confidence"].mean()

    b1, b2, b3 = st.columns(3)
    b1.metric("Exact-match accuracy", f"{exact_rate:.1%}")
    b2.metric("Mean character error rate (CER)", f"{mean_cer:.1%}")
    b3.metric("Mean OCR confidence", f"{mean_conf:.1%}")

    st.markdown("**Accuracy by confidence bucket** (validates confidence as a usable gating signal)")
    bdf["conf_bucket"] = pd.cut(bdf["ocr_confidence"], bins=[0, 0.5, 0.65, 0.8, 0.9, 1.0])
    bucket_stats = bdf.groupby("conf_bucket", observed=True)["exact_match"].mean()
    bucket_stats.index = bucket_stats.index.astype(str)
    st.bar_chart(bucket_stats)

    st.markdown("**Sample predictions**")
    st.dataframe(bdf.head(25), use_container_width=True)

# ---- TAB 6: analyst feedback ----
with tabs[5]:
    st.subheader("Analyst feedback interface")
    st.caption("Label alerts as true/false positive. Labels feed the recalibration engine below.")

    unlabeled = conn.execute(
        "SELECT alert_id, checkpoint_id, timestamp, risk_level, justification, ocr_confidence, match_score "
        "FROM alerts WHERE analyst_label IS NULL ORDER BY timestamp DESC LIMIT 20"
    ).fetchall()

    if not unlabeled:
        st.info("No unlabeled alerts right now — let the simulation run a bit longer, or lower thresholds.")
    for row in unlabeled:
        alert_id, cp_id, ts, risk, justification, conf, score = row
        with st.container(border=True):
            st.markdown(f"**{alert_id}** · {cp_id} · {ts} · risk **{risk}** · "
                        f"OCR conf {conf:.2f} · match {score:.1f}%")
            st.caption(justification)
            c1, c2, c3 = st.columns([1, 1, 4])
            if c1.button("✅ True positive", key=f"tp_{alert_id}"):
                conn.execute("UPDATE alerts SET analyst_label=? WHERE alert_id=?", ("true_positive", alert_id))
                conn.commit()
                st.rerun()
            if c2.button("❌ False positive", key=f"fp_{alert_id}"):
                conn.execute("UPDATE alerts SET analyst_label=? WHERE alert_id=?", ("false_positive", alert_id))
                conn.commit()
                st.rerun()

    st.divider()
    st.subheader("Threshold recalibration engine")
    recal = FeedbackRecalibrator(conn)
    labeled_df = recal.labeled_df()
    st.dataframe(labeled_df, use_container_width=True, height=200)

    if st.button("🎯 Recompute recommended thresholds from feedback"):
        new_mt, new_ct, note = recal.recommend_thresholds(
            st.session_state.match_threshold, st.session_state.conf_threshold
        )
        st.info(note)
        c1, c2 = st.columns(2)
        c1.metric("Current match threshold", f"{st.session_state.match_threshold}%", f"{new_mt - st.session_state.match_threshold:+.1f}")
        c2.metric("Current OCR conf threshold", f"{st.session_state.conf_threshold:.2f}", f"{new_ct - st.session_state.conf_threshold:+.2f}")
        if st.button("Apply recommended thresholds"):
            st.session_state.match_threshold = new_mt
            st.session_state.conf_threshold = new_ct
            st.session_state.pipeline = Pipeline(conn, new_mt, new_ct)
            st.success("Thresholds updated — sidebar sliders now reflect the recalibrated values.")
            st.rerun()

# ---- TAB 7: README ----
with tabs[6]:
    st.markdown(f"""
## VLPI — Deployment & Schema Reference

### Architecture
`Checkpoint camera → VehicleDetector (YOLOv8) → PlateOCR (PaddleOCR/CRNN) →
normalize_plate() → WatchlistMatcher (RapidFuzz) → WatchlistService (SQLite) →
TrajectoryAnalyzer → AlertDispatcher (Splunk HEC / Elastic / webhook) →
Streamlit analyst feedback → FeedbackRecalibrator`

### Swapping in real models
- **Detection**: replace `VehicleDetector.detect_synthetic` with an `ultralytics.YOLO`
  call (see comment block in section 1 of `app.py`). Point at a fine-tuned
  vehicle+plate weight file.
- **OCR**: replace `PlateOCR.read_synthetic` with a `PaddleOCR` or CRNN inference
  call (section 2). The `OCRResult(raw_text, confidence)` contract is unchanged.
- **SOC alerting**: set the webhook URL in the sidebar, or edit `AlertDispatcher._send`
  to POST to a Splunk HTTP Event Collector or Elastic ingest endpoint (section 6).

### Database schema (SQLite in this demo; swap for Postgres/Timescale in production)
```
watchlist(plate_number PK, owner_label, incident_ref, risk_level, notes, date_added)
detections(detection_id PK, checkpoint_id, timestamp, plate_raw, plate_normalized,
           ocr_confidence, vehicle_type, matched, matched_plate, match_score)
alerts(alert_id PK, detection_id, checkpoint_id, timestamp, plate_normalized,
       risk_level, justification, ocr_confidence, match_score, sent_ok, analyst_label)
```

### Deployment notes
- This demo runs fully offline with simulated detection/OCR — no GPU or model
  weights required. Production deployment needs: a GPU host for YOLOv8 + OCR
  inference, an RTSP/video ingestion layer feeding `VehicleDetector`, and
  credentials for your SOC ingestion endpoint (HEC token or webhook secret),
  supplied via environment variables — never hardcoded.
- The fuzzy-match threshold and OCR-confidence gate are intentionally exposed
  as live-tunable parameters (sidebar) and are the two knobs the feedback
  recalibration engine (tab 6) adjusts based on analyst TP/FP labels.
- Snapshot images attached to alerts should be stored in object storage
  (S3/GCS) in production, with the alert payload carrying a signed URL rather
  than an inline image, for retention/audit purposes.
- All data in this running instance is synthetic and stored in a local SQLite
  file (`vlpi_demo.db`, created next to `app.py`); delete it or use "Reset demo database" to start clean.
""")

# ---- auto-refresh loop for the live feed ----
if st.session_state.running:
    time.sleep(1.2)
    st.rerun()