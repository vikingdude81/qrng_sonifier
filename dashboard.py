#!/usr/bin/env python3
"""
Standalone QRNG Sonifier web dashboard.

Wires the sonification pipeline (ingest -> features -> anomaly triggers ->
BH-FDR multiplicity accounting) directly into the Flask/SocketIO dashboard, so
the whole thing runs as one process with no audio dependencies.

Data sources
------------
  live (default)    ANU quantum RNG service via QRNGIngestor
  --replay FILE     offline archive replay via ReplayIngestor (one byte per
                    sample: raw uint8 captures, ANU dumps, CipherStone, etc.)

Examples
--------
  python dashboard.py                          # live ANU stream, port 5000
  python dashboard.py --replay capture.bin --loop --rate 8192
  python dashboard.py --port 8050 --window 1024 --step 256 --no-anomaly
"""
from __future__ import annotations

import argparse
import dataclasses
import logging
import threading
import time
from typing import Optional

import numpy as np

from ingest import QRNGIngestor, ReplayIngestor
from features import FeatureEngine, FeatureFrame
from anomaly_triggers import AnomalyDetector, AnomalyEvent
from web_dashboard.app import QRNGDashboard, generate_templates

logger = logging.getLogger("qrng.dashboard")


# --------------------------------------------------------------------------- #
#  Serialization helpers (numpy -> JSON-safe)
# --------------------------------------------------------------------------- #

def frame_to_dict(frame: FeatureFrame, index: int) -> dict:
    """Serialize a FeatureFrame for the dashboard API (drops raw_window,
    assigns the rolling frame index the dashboard expects)."""
    d = dataclasses.asdict(frame)
    d.pop("raw_window", None)
    d["index"] = index
    return {k: (float(v) if isinstance(v, np.floating) else v) for k, v in d.items()}


def event_to_dict(event: AnomalyEvent) -> dict:
    """Serialize an AnomalyEvent for the dashboard API."""
    d = dataclasses.asdict(event)
    extra = d.get("extra") or {}
    d["extra"] = {k: (float(v) if isinstance(v, np.floating) else v)
                  for k, v in extra.items()}
    return d


# --------------------------------------------------------------------------- #
#  Feeder thread: ingest -> features -> triggers -> dashboard
# --------------------------------------------------------------------------- #

def feeder(dashboard: QRNGDashboard, ingestor, engine: FeatureEngine,
           detector: Optional[AnomalyDetector], duration: Optional[float] = None,
           fdr_every: int = 32) -> None:
    """Consume batches from the ingestor and push frames/events into the
    dashboard until the source is exhausted or --duration elapses."""
    ingestor.start()
    dashboard.start_streaming()
    t0 = time.time()
    frames_pushed = 0
    exhausted = False

    while True:
        if duration is not None and (time.time() - t0) >= duration:
            logger.info("duration reached (%.1fs); stopping feeder", duration)
            break

        batch = ingestor.get_batch(timeout=1.0)
        if batch is None:
            continue
        if len(batch) == 0:
            # ReplayIngestor EOF marker: source done, keep serving final state.
            logger.info("stream exhausted; serving final state")
            exhausted = True
            break

        for frame in engine.push(batch):
            dashboard.push_frame(frame_to_dict(frame, frames_pushed))
            frames_pushed += 1
            if detector is not None:
                for event in detector.push(frame):
                    dashboard.push_anomaly(event_to_dict(event))
            if detector is not None and frames_pushed % fdr_every == 0:
                dashboard.push_fdr(detector.fdr_summary())

    if detector is not None:
        dashboard.push_fdr(detector.fdr_summary())
        report_path = detector.close()
        logger.info("FDR report written: %s", report_path)

    ingestor.stop()
    if not exhausted:
        logger.info("feeder stopped")


# --------------------------------------------------------------------------- #
#  CLI
# --------------------------------------------------------------------------- #

def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Standalone QRNG Sonifier dashboard")
    src = p.add_argument_group("data source")
    src.add_argument("--replay", type=str, default=None, metavar="FILE",
                     help="replay a raw uint8 archive file instead of live ANU")
    src.add_argument("--loop", action="store_true",
                     help="with --replay: loop the archive instead of stopping at EOF")
    src.add_argument("--rate", type=float, default=0.0,
                     help="with --replay: cap throughput at N samples/sec (0 = unlimited)")
    src.add_argument("--batch-size", type=int, default=1024,
                     help="samples per ingest batch (default 1024)")

    feat = p.add_argument_group("features")
    feat.add_argument("--window", type=int, default=512, help="sliding window size")
    feat.add_argument("--step", type=int, default=128, help="emit every N samples")
    feat.add_argument("--history", type=int, default=200, help="rolling history size")

    srv = p.add_argument_group("server")
    srv.add_argument("--host", type=str, default="127.0.0.1")
    srv.add_argument("--port", type=int, default=5000)
    srv.add_argument("--no-anomaly", action="store_true",
                     help="disable anomaly triggers (features only)")

    run = p.add_argument_group("run")
    run.add_argument("--duration", type=float, default=None,
                     help="stop the feeder after N seconds (server stays up)")
    run.add_argument("--output-dir", type=str, default="./output_dashboard",
                     help="where to write the anomaly log + FDR report")
    run.add_argument("--verbose", action="store_true", default=True)
    return p.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    logging.basicConfig(
        level=logging.INFO if args.verbose else logging.WARNING,
        format="%(asctime)s %(levelname)-7s %(name)s: %(message)s",
    )

    # Build the ingestor
    if args.replay:
        ingestor = ReplayIngestor(
            path=args.replay, batch_size=args.batch_size,
            loop=args.loop, rate_limit=args.rate, verbose=args.verbose,
        )
    else:
        ingestor = QRNGIngestor(batch_size=args.batch_size, verbose=args.verbose)

    engine = FeatureEngine(window=args.window, step=args.step, history=args.history)
    detector = None if args.no_anomaly else AnomalyDetector(
        output_dir=args.output_dir, audio=False,
    )

    dashboard = QRNGDashboard(host=args.host, port=args.port)
    dashboard.setup_routes()
    generate_templates()

    feeder_thread = threading.Thread(
        target=feeder,
        args=(dashboard, ingestor, engine, detector, args.duration),
        daemon=True,
    )
    feeder_thread.start()

    logger.info("QRNG Sonifier dashboard at http://%s:%d  (source=%s)",
                args.host, args.port,
                f"replay:{args.replay}" if args.replay else "live ANU")
    try:
        dashboard.socketio.run(dashboard.app, host=args.host, port=args.port,
                               allow_unsafe_werkzeug=True)
    except KeyboardInterrupt:
        logger.info("shutting down")
    finally:
        ingestor.stop()
        if detector is not None:
            try:
                detector.close()
            except Exception:
                pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())