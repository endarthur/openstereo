import sys

from openstereo.gui.app import main

# guard needed: background computations use 'spawn' worker processes, which
# import the main module under another name
if __name__ == "__main__":
    sys.exit(main())
