"""Train one detector from the study configuration."""

import sys

from dsdp.cli import main

if __name__ == "__main__":
    main(["train", *sys.argv[1:]])
