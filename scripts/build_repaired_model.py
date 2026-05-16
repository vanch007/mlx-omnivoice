#!/usr/bin/env python3
from __future__ import annotations

import argparse

from mlx_omnivoice.build import build_repaired_model


def main() -> None:
    parser = argparse.ArgumentParser(description="Build a dedicated MLX OmniVoice package")
    parser.add_argument("--source", required=True)
    parser.add_argument("--output-root", default="models")
    parser.add_argument("--output-name", default="OmniVoice")
    parser.add_argument("--variant", choices=["8bit", "bf16"], default="8bit")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    print(
        build_repaired_model(
            source=args.source,
            output_root=args.output_root,
            output_name=args.output_name,
            variant=args.variant,
            force=args.force,
        )
    )


if __name__ == "__main__":
    main()
