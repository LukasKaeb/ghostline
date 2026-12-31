"""Hash every field of each non-prison replay. Run in the project's virtual environment.

base=$(mktemp -d)
git archive 7983198 autotrack | tar -x -C "$base"
PYTHONPATH="$base" python scripts/check_snapshots.py > "$base/before"
python scripts/check_snapshots.py | diff -u "$base/before" -
"""

import hashlib
import pickle
from concurrent.futures import ProcessPoolExecutor

from autotrack.city import CHALLENGES
from autotrack.session import Session


def digest(name):
    session = Session(17, challenge=name)
    result = hashlib.sha256()
    for _ in range(280):
        result.update(pickle.dumps(session.step(), protocol=5))
    return f"{name} {result.hexdigest()}"


if __name__ == "__main__":
    with ProcessPoolExecutor(4) as pool:
        for line in pool.map(digest, (name for name in CHALLENGES if name != "prison")):
            print(line)
