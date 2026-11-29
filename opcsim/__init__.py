"""OPC compute capacity planner: demand model, runtime model, schedulers, simulator, capacity look-ahead."""
import os

# scikit-learn's tree predictor uses OpenMP; on small batches extra threads only add
# overhead (and spin-wait badly on busy machines), so default to one thread.
os.environ.setdefault("OMP_NUM_THREADS", "1")

__version__ = "0.1.0"
