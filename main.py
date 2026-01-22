#!/usr/bin/env python
import importlib
import sys

import tyro
from jaxtyping import install_import_hook

try:
    algorithm = sys.argv.pop(1)
except IndexError:
    sys.stderr.write("Pass the algorithm name\n")
    sys.exit(1)

# https://docs.kidger.site/jaxtyping/api/runtime-type-checking/
with install_import_hook("minizero", "beartype.beartype"):
    from minizero.utils import run

    module = importlib.import_module(f"minizero.{algorithm}")
    config = tyro.cli(module.TrainConfig)
    run(config, module.make_states, module.train)
