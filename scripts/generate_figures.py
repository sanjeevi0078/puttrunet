"""CLI wrapper to generate PuttruNet Part F figures into reports/figures/."""

from __future__ import annotations

import json

from puttrunet.figures import generate_all_figures


if __name__ == "__main__":
    print(json.dumps(generate_all_figures(), indent=2))
