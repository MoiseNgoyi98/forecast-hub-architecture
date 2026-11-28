"""Shared set-up of the pytest session.

PyTorch and LightGBM load two different OpenMP runtimes. When LightGBM's is
loaded first (tests/test_lgbm.py imports the LightGBM adapter when it is
collected) and a network is trained later in the same process, the process
can crash with a segmentation fault; with PyTorch's runtime loaded first, the
two coexist. Importing PyTorch here, before any test module, makes every
subset of test files safe.

This applies to test processes only. Production runs never mix the two: each
run is its own process and the model factory imports one framework, and the
LightGBM checks of the tests run in a separate interpreter
(tests/lgbm_worker.py) that never imports PyTorch.
"""

import torch  # noqa: F401  (imported for its OpenMP runtime, see above)
