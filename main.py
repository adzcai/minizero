#!/usr/bin/env python

import sys
from contextlib import nullcontext

from jaxtyping import install_import_hook

try:
    algorithm = sys.argv.pop(1)
    prefix = "--algorithm"
    if algorithm.startswith(prefix):
        algorithm = algorithm[len(prefix) + 1 :]
except IndexError:
    sys.stderr.write("Pass the algorithm name\n")
    sys.exit(1)

CHECK_TYPES = False  # https://docs.kidger.site/jaxtyping/api/runtime-type-checking/
with install_import_hook("minizero", "beartype.beartype") if CHECK_TYPES else nullcontext():
    import importlib

    import tyro

    from minizero.utils import run

    module = importlib.import_module(f"minizero.{algorithm}")
    config = tyro.cli(module.TrainConfig)
    run(config, module.make_states, module.train)
