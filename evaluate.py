"""Evaluate one validation-selected checkpoint on a named split."""

import sys

from dsdp.cli import main

if __name__ == "__main__":
    main(["eval", *sys.argv[1:]])
