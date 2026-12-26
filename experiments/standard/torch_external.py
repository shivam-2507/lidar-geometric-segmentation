"""Use the host telemetry collector with the shared harness inside Docker."""

import sys
from run import main

if __name__ == "__main__":
    main(*sys.argv[1:], external=True)
