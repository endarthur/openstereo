"""Run a paleostress bootstrap in a separate process.

Protocol: a pickled ``(args, kwargs)`` tuple for
:func:`openstereo.core.paleostress.bootstrap` on stdin; the pickled
BootstrapResult - or the ValueError it raised - on stdout. The process
lowers its own priority, and the caller limits BLAS/OpenMP to one thread,
so the interface keeps a free core and no GIL is shared with it.
"""
import os
import pickle
import sys


def main() -> int:
    if hasattr(os, "nice"):
        os.nice(10)
    args, kwargs = pickle.load(sys.stdin.buffer)
    from openstereo.core.paleostress import bootstrap_or_error
    pickle.dump(bootstrap_or_error(args, kwargs), sys.stdout.buffer)
    sys.stdout.buffer.flush()
    return 0


if __name__ == "__main__":
    sys.exit(main())
