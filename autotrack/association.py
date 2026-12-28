"""Which detection shows which target? Weighs the possible answers instead of picking one.

A group is a set of tracks that one detection may show: a single track, or several that the sensor
cannot tell apart. An explanation of a scan gives each detection to one group or to a false alarm,
and no track to two detections. The other tracks were missed.
"""

import numpy as np
from scipy.special import ndtr

MAX_GROUP = 3
MAX_CLUSTER = 14  # the work doubles with each further track or detection


def unresolved_groups(Z: np.ndarray, variances: np.ndarray, sensor) -> tuple[np.ndarray, np.ndarray]:
    """All groups, and the probability that the sensor cannot tell their members apart.

    Z, variances: noise-free measurement expected for each track, both (tracks, k).
    Returns the groups as (groups, tracks) booleans. The single tracks come first, in order.
    """
    limit = sensor.resolution * sensor.sigmas
    apart = sensor.residual(Z[:, None], Z[None])
    sigma = np.sqrt(variances[:, None] + variances[None])
    close = np.prod(ndtr((limit - apart) / sigma) - ndtr((-limit - apart) / sigma), axis=2)
    groups = last = {(i,): 1.0 for i in range(len(Z))}
    for _ in range(MAX_GROUP - 1):
        grown = {}
        for members, p in last.items():
            for i, q in enumerate(close[list(members)].max(axis=0)):
                if q > 0.05 and i not in members:
                    key = tuple(sorted((*members, i)))
                    grown[key] = max(grown.get(key, 0.0), p * q)
        groups, last = groups | grown, grown
    member = np.zeros((len(groups), len(Z)), bool)
    for row, members in zip(member, groups):
        row[list(members)] = True
    return member, np.array(list(groups.values()))


def explain(member: np.ndarray, odds: np.ndarray, missed: np.ndarray) -> np.ndarray:
    """Probability that each detection shows each group: (groups, detections).

    member: which tracks belong to each group, see `unresolved_groups`.
    odds: (groups, detections) likelihood of the detection if it shows the group, relative to a false alarm.
    missed: probability of not detecting each track.

    Explanations that give the same detections to the same tracks, only in another order, count as
    one, the best of them (JPDA*). Averaging over them would pull tracks that are close to each
    other onto the same spot.
    """
    shares = np.zeros_like(odds)
    linked = odds > 1e-3
    cut = 1e-3
    while (clusters := _clusters(member, linked)) and max(len(t) + len(d) for t, d in clusters) > MAX_CLUSTER:
        linked &= odds > cut * odds.max(axis=0)  # too much work, so ignore the weakest links
        cut *= 3
    for tracks, detections in clusters:
        groups = np.flatnonzero((linked[:, detections]).any(axis=1))
        # Sets of tracks are bit masks, and so are sets of detections. best[d, t] is the weight of
        # the best way to show the tracks t with the detections d. It grows by one detection at a time.
        bits = member[np.ix_(groups, tracks)] @ (1 << np.arange(len(tracks)))
        masks = np.arange(1 << len(tracks))
        possible = (masks & bits[:, None]) == bits[:, None]
        rest = masks & ~bits[:, None]
        best = np.where(masks == 0, 1.0, 0.0)[None]
        choices = []
        for j in detections:
            weight = np.where(possible, best[:, rest], 0) * (odds * linked)[groups, j][:, None]
            choices.append(weight.argmax(axis=1))
            best = np.concatenate([best, weight.max(axis=1)])
            best /= best.max()
        shown = masks[:, None] >> np.arange(len(tracks)) & 1
        best *= np.where(shown, 1.0, missed[tracks]).prod(axis=1)
        d, t = np.nonzero(best)
        weight = best[d, t] / best.sum()
        for bit, j in reversed(list(enumerate(detections))):
            here = d >> bit & 1 == 1
            d[here] ^= 1 << bit
            choice = choices[bit][d[here], t[here]]
            np.add.at(shares[:, j], groups[choice], weight[here])
            t[here] ^= bits[choice]
    return shares


def _clusters(member: np.ndarray, linked: np.ndarray) -> list[tuple[np.ndarray, np.ndarray]]:
    """Tracks and detections that have to be explained together, because they compete for each other."""
    clusters = []
    for j in np.flatnonzero(linked.any(axis=0)):
        tracks, detections = member[linked[:, j]].any(axis=0), [j]
        apart = []
        for other in clusters:
            if (other[0] & tracks).any():
                tracks, detections = tracks | other[0], other[1] + detections
            else:
                apart.append(other)
        clusters = [*apart, (tracks, detections)]
    return [(np.flatnonzero(tracks), sorted(detections)) for tracks, detections in clusters]
