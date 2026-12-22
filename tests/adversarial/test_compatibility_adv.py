"""Adversarial tests for aim.compatibility (specs/compatibility.md).

Written by the verifier for issue #59. The author's tests already prove the table, the
helpers and the argument checks; these cover the two rules of the spec they leave out.
"""

import subprocess
import sys
from pathlib import Path

import aim.compatibility
from aim.compatibility import COMPATIBLE_PAIRS

# Run in a fresh interpreter: records every attempt to import SUMO's Python packages, even
# one hidden in a ``try``/``except ImportError`` or made by another aim module.
IMPORT_PROBE = """
import sys

class Recorder:
    def find_spec(self, name, path=None, target=None):
        if name.partition(".")[0] in ("traci", "libsumo", "sumolib"):
            print(name)
        return None

sys.meta_path.insert(0, Recorder())
sys.path.insert(0, sys.argv[1])
import aim.compatibility
print("imported", aim.compatibility.__file__)
"""


def test_compatible_pairs_is_immutable_as_a_whole() -> None:
    """Risk: a mutable table that any caller could change, silently allowing a collision.

    Spec, Rules: ``COMPATIBLE_PAIRS`` is a ``frozenset`` of ``frozenset``s. The author's
    tests check only the inner pairs, so they still pass if the outer one is a ``set``.
    """
    assert isinstance(COMPATIBLE_PAIRS, frozenset)
    assert all(isinstance(pair, frozenset) for pair in COMPATIBLE_PAIRS)


def test_importing_compatibility_never_imports_sumo() -> None:
    """Risk: the optimizers, which will use this module, start depending on SUMO or TraCI."""
    source = Path(aim.compatibility.__file__)
    probe = subprocess.run(
        [sys.executable, "-c", IMPORT_PROBE, str(source.parents[1])],
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert probe.returncode == 0, probe.stderr
    assert probe.stdout.splitlines() == [f"imported {source}"]
