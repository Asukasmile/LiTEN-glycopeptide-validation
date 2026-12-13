# Regenerate the geometry test sets

From `test/`, run `python -B glycopeptide_baseline/build_independent_conformer_test_sets.py --output glycopeptide_baseline/replicas_100ns/independent_liten_test_sets_reproduced`. Use the existing LiTEN environment with NumPy, SciPy, Pandas, scikit-learn, MDTraj, OpenMM and Matplotlib. The original DCD archives and prior diagnostic XYZ files are expected at their repository locations.

The `frame_state_assignments/` directory contains all 59,700 post-burn-in frames, including frames outside the angular cores. The compressed CSV files are ordered by replica and time. Read them from the dataset directory with:

```python
from pathlib import Path
import pandas as pd

paths = sorted(Path("frame_state_assignments").glob("*.csv.gz"))
frames = pd.concat((pd.read_csv(path) for path in paths), ignore_index=True)
```

The original DCD trajectories are required to regenerate the selections.
