"""Command-line interface.

Examples (from the project root)::

    PYTHONPATH=src python -m face_toolkit demo
    PYTHONPATH=src python -m face_toolkit evaluate --identities 30
    PYTHONPATH=src python -m face_toolkit generate --count 5 --out data/gallery.json
    PYTHONPATH=src python -m face_toolkit report --format html --out report.html
    PYTHONPATH=src python -m face_toolkit identify --probe-index 3 --gallery data/gallery.json
"""

import argparse
import json
import sys

from . import __version__
from .config import ToolkitConfig
from .errors import ToolkitError
from .pipeline import RecognitionPipeline
from .reporting import html_report, json_report
from .storage import load_gallery, save_gallery
from .synthetic import SyntheticGenerator


def build_parser():
    parser = argparse.ArgumentParser(
        prog="face-toolkit",
        description="Face Recognition Toolkit (synthetic data only).")
    parser.add_argument("--version", action="version",
                        version=f"face-toolkit {__version__}")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--threshold", type=float, default=0.55)
    parser.add_argument("--metric", choices=("cosine", "euclidean", "manhattan"),
                        default="cosine")
    sub = parser.add_subparsers(dest="command", required=True)

    demo = sub.add_parser("demo", help="run the full synthetic demo")
    demo.add_argument("--identities", type=int, default=12)

    ev = sub.add_parser("evaluate", help="verification/identification metrics")
    ev.add_argument("--identities", type=int, default=20)
    ev.add_argument("--pairs", type=int, default=5)
    ev.add_argument("--noise", type=float, default=0.08)

    gen = sub.add_parser("generate", help="generate + save a synthetic gallery")
    gen.add_argument("--count", type=int, default=10)
    gen.add_argument("--samples", type=int, default=3)
    gen.add_argument("--out", default="data/gallery.json")

    rep = sub.add_parser("report", help="emit a Markdown/HTML/JSON report")
    rep.add_argument("--identities", type=int, default=12)
    rep.add_argument("--format", choices=("markdown", "html", "json"),
                     default="markdown")
    rep.add_argument("--out", default=None)

    ident = sub.add_parser("identify", help="identify a synthetic probe")
    ident.add_argument("--probe-index", type=int, required=True)
    ident.add_argument("--identities", type=int, default=12,
                       help="gallery size when --gallery is not given")
    ident.add_argument("--gallery", default=None,
                       help="path to a saved gallery JSON")
    ident.add_argument("--top-k", type=int, default=5)

    ver = sub.add_parser("verify", help="verify a synthetic probe 1:1")
    ver.add_argument("--probe-index", type=int, required=True)
    ver.add_argument("--claimed-index", type=int, required=True)
    ver.add_argument("--identities", type=int, default=12)

    scene = sub.add_parser("scene", help="synthetic detection/alignment scene")
    scene.add_argument("--faces", type=int, default=3)
    scene.add_argument("--duplicates", type=int, default=2)

    sub.add_parser("info", help="print version and configuration")
    return parser


def _pipeline(args):
    config = ToolkitConfig(seed=args.seed, threshold=args.threshold,
                           metric=args.metric)
    return RecognitionPipeline(config)


def _emit(text, out=None):
    if out:
        with open(out, "w", encoding="utf-8") as handle:
            handle.write(text)
        print(json.dumps({"written": out, "bytes": len(text.encode())}))
    else:
        print(text, end="" if text.endswith("\n") else "\n")


def main(argv=None):
    args = build_parser().parse_args(argv)
    try:
        if args.command == "info":
            config = ToolkitConfig(seed=args.seed, threshold=args.threshold,
                                   metric=args.metric)
            print(json.dumps({"name": "face-recognition-toolkit",
                              "version": __version__, "synthetic_only": True,
                              "config": config.to_dict()}, indent=2))
            return 0
        pipeline = _pipeline(args)
        if args.command == "demo":
            print(json.dumps(pipeline.run_demo(args.identities), indent=2))
        elif args.command == "evaluate":
            metrics = pipeline.evaluate(args.identities, args.pairs, args.noise)
            print(json.dumps({"verification": metrics["verification"],
                              "identification": {
                                  k: v for k, v in metrics["identification"].items()
                                  if k != "cmc"}}, indent=2))
        elif args.command == "generate":
            pipeline.enroll_synthetic(args.count, args.samples)
            save_gallery(pipeline.gallery, args.out)
            print(json.dumps({"saved": args.out,
                              "gallery": pipeline.gallery.stats()}, indent=2))
        elif args.command == "report":
            pipeline.enroll_synthetic(args.identities)
            if args.format == "json":
                _emit(json_report(pipeline.gallery.stats()), args.out)
            elif args.format == "html":
                _emit(html_report(pipeline.report()), args.out)
            else:
                _emit(pipeline.report(), args.out)
        elif args.command == "identify":
            if args.gallery:
                gallery = load_gallery(args.gallery)
                generator = SyntheticGenerator(seed=args.seed,
                                               embedding_dim=gallery.config.embedding_dim)
                probe = generator.make_probe(args.probe_index)
                result = gallery.identify(probe, top_k=args.top_k)
            else:
                pipeline.enroll_synthetic(args.identities)
                result = pipeline.identify_probe(args.probe_index,
                                                 top_k=args.top_k)
            print(json.dumps(result.to_dict(), indent=2))
        elif args.command == "verify":
            pipeline.enroll_synthetic(args.identities)
            result = pipeline.verify_probe(
                args.probe_index, claimed_id=f"syn-{args.claimed_index:04d}")
            print(json.dumps(result.to_dict(), indent=2))
        elif args.command == "scene":
            scene = pipeline.process_scene(args.faces, args.duplicates)
            blobs = pipeline.process_blob_image()
            print(json.dumps({
                "raw_detections": scene["raw_detections"],
                "kept_detections": scene["kept_detections"],
                "poses": [d["pose"] for d in scene["detections"]],
                "blob_image": {"planted": blobs["blobs_planted"],
                               "detected": len(blobs["detections"])},
            }, indent=2))
        return 0
    except ToolkitError as exc:
        print(json.dumps(exc.to_dict()), file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
