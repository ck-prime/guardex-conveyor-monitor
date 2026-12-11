import argparse
import json
import logging
import shutil
import sys
from pathlib import Path

import cv2
import numpy as np

from app.config import ROOT, read_config
from app.pipeline import run
from app.video import VideoSource


def inspect(source, out):
    out.mkdir(parents=True, exist_ok=True)
    with VideoSource(source) as video:
        print(json.dumps({"frames": video.frames, "fps": video.fps,
                          "width": video.cap.get(cv2.CAP_PROP_FRAME_WIDTH),
                          "height": video.cap.get(cv2.CAP_PROP_FRAME_HEIGHT)}, indent=2))
        interval = max(1, round(video.fps))
        tiles = []
        for packet in video:
            if packet.frame_id % interval == 0:
                path = out/f"frame-{packet.frame_id:04d}.jpg"
                cv2.imwrite(str(path), packet.frame)
                tile = cv2.resize(packet.frame, (640, 360))
                cv2.putText(tile, f"{packet.source_timestamp:.2f}s", (10, 30), 0, .8, (255, 255, 255), 2)
                tiles.append(tile)
            if len(tiles) >= 12:
                break
        if tiles:
            while len(tiles) % 2:
                tiles.append(np.zeros_like(tiles[0]))
            cv2.imwrite(str(out/"contact.jpg"), np.vstack([np.hstack(tiles[i:i+2]) for i in range(0,len(tiles),2)]))


def main():
    parser = argparse.ArgumentParser(description="Guardex conveyor monitor")
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("inspect", "process", "live", "benchmark"):
        cmd = commands.add_parser(name)
        cmd.add_argument("--source", required=True)
        cmd.add_argument("--config", type=Path)
        cmd.add_argument("--output", type=Path)
        if name == "live":
            cmd.add_argument("--realtime", action="store_true")
            cmd.add_argument("--record", action="store_true")
    args = parser.parse_args()
    source = int(args.source) if args.source.isdecimal() else args.source
    if args.command == "inspect":
        inspect(source, args.output or ROOT/"outputs/inspection")
        return
    path = args.config
    if path is None and not isinstance(source, int) and Path(source).resolve() == ROOT/"sample_video.mp4":
        path = ROOT/"configs/sample_video.json"
    config = read_config(path)
    directory = args.output or ROOT/"outputs"/args.command
    if args.command == "benchmark":
        for mode, size, interval in (("foreground", 416, 1), ("yolo", 416, 1),
                                     ("hybrid", 320, 1), ("hybrid", 416, 1),
                                     ("hybrid", 640, 1), ("hybrid", 416, 2),
                                     ("hybrid", 416, 3)):
            name = f"{mode}-{size}-{interval}"
            try:
                summary = run(source, config.model_copy(update={"mode":mode,"image_size":size,"interval":interval}),
                              directory/name, record=False)
            except (ImportError, FileNotFoundError) as error:
                logging.warning("%s skipped: %s", name, error)
                continue
            print(name, json.dumps(summary), flush=True)
        return
    destination = directory if args.command == "process" and directory.suffix == ".mp4" else None
    if destination:
        directory = destination.parent/destination.stem
    summary = run(source, config, directory, record=args.command == "process" or args.record,
                  realtime=args.command == "live" and args.realtime)
    if destination:
        shutil.copyfile(directory/"annotated.mp4", destination)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    try:
        main()
    except KeyboardInterrupt:
        sys.exit(130)
    except (ValueError, RuntimeError, OSError) as error:
        logging.error("%s", error)
        sys.exit(1)

