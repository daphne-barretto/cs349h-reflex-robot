"""Sweep runner: python scripts/sweep.py run configs/sweeps/<x>.json [--jobs N] [--dry-run]
                 python scripts/sweep.py summarize runs/<sweep_dir>"""
from reflexbot.sweep import main

if __name__ == "__main__":
    main()
