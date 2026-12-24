"""Single-image prediction using a selected checkpoint from this implementation."""

import sys

from dsdp.cli import main

if __name__ == "__main__":
    main(["predict", *sys.argv[1:]])
