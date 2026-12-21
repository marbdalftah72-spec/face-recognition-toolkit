"""Runnable end-to-end example.

    PYTHONPATH=src python3 examples/demo.py
"""

import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from face_toolkit import RecognitionPipeline, ToolkitConfig
from face_toolkit.api import ToolkitAPI


def main():
    pipeline = RecognitionPipeline(ToolkitConfig(seed=42))
    demo = pipeline.run_demo(n_identities=12)
    print(json.dumps(demo, indent=2))

    print("\n--- API facade ---")
    api = ToolkitAPI(ToolkitConfig(seed=7))
    print(api.handle("POST", "/identities/synthetic", {"count": 8})[0])
    status, body = api.handle("POST", "/identify",
                              {"probe_index": 3, "top_k": 3})
    print(status, json.dumps(body["identification"], indent=2))

    print("\n--- Report (first lines) ---")
    print("\n".join(pipeline.report().splitlines()[:14]))


if __name__ == "__main__":
    main()
