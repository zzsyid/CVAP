#!/usr/bin/env python3
"""Profile paired interventions. See README for the manifest format."""

import argparse
import sys
from pathlib import Path

# allow `import profiling_mvp` from the project root
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from profiling_mvp.runner_v2 import run_profile_v2  # noqa: E402


def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--manifest", required=True)
    p.add_argument("--config",   required=True)
    p.add_argument("--out-dir",  required=True)
    p.add_argument("--detector", default="heuristic")
    p.add_argument("--detector-plugin", default=None)
    p.add_argument("--include-extras",   action="store_true")
    p.add_argument("--include-proxies",  action="store_true")
    p.add_argument("--perceptual-tier-path", default=None,
                   help="Optional tier override YAML")
    p.add_argument("--num-workers", type=int, default=1)
    p.add_argument("--resume",      action="store_true")
    p.add_argument("--save-every",  type=int, default=20)
    return p.parse_args()


def main():
    args = parse_args()
    run_profile_v2(
        manifest_path=args.manifest,
        config_path=args.config,
        out_dir=args.out_dir,
        detector_name=args.detector,
        detector_plugin=args.detector_plugin,
        include_extras=args.include_extras,
        include_proxies=args.include_proxies,
        perceptual_tier_path=args.perceptual_tier_path,
        num_workers=args.num_workers,
        resume=args.resume,
        save_every=args.save_every,
    )


if __name__ == "__main__":
    main()
