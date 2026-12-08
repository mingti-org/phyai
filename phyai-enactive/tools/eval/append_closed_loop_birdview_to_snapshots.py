#!/usr/bin/env python3
"""Compatibility wrapper for the installable closed-loop birdview command."""

from enactive.evaluation.online.birdview_snapshots import main


if __name__ == "__main__":
    raise SystemExit(main())
