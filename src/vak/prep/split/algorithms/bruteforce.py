from __future__ import annotations

import math
import random
from typing import Union

import numpy as np

from .validate import validate_split_durations


def unique_set_from_labels(labels: list[np.array]):
    """Helper function to generate the set of unique labels in a list of label arrays.

    Used for comparison with ``labelset``.
    """
    all_lbls = [lbl for lbl_arr in labels for lbl in lbl_arr]
    return set(all_lbls)


def validate_labels(labels: list[np.array], labelset: set) -> None:
    """Validate that the unique set of label classes from ``labels``
    equals ``labelset``."""
    uniq_labels = unique_set_from_labels(labels)
    if not uniq_labels == labelset:
        if uniq_labels < labelset:
            missing = labelset - uniq_labels
            raise ValueError(
                f"Unable to split using this labelset: {labelset}. "
                f"The following classes of label do not appear in the list of label arrays: {missing}\n"
                "To fix, either remove those classes from the labelset, "
                "or add vocalizations to the dataset containing the missing labels."
            )
        elif uniq_labels > labelset:
            extra = uniq_labels - labelset
            raise ValueError(
                f"Unable to split using this labelset: {labelset}. "
                f"The following classes of label that are not in labelset are found "
                f"in the list of label arrays: {extra}\n"
                "To fix, either add these classes to the labelset, "
                "or remove the vocalizations from the dataset that contain these labels."
            )
        elif uniq_labels & labelset == set():
            raise ValueError(
                f"Unable to split using this labelset: {labelset}. "
                f"None of the label classes are found in the set of "
                f"unique labels from the list of label arrays: {uniq_labels}."
            )


def brute_force(
    durs: list[float],
    labels: list[np.ndarray],
    labelset: set,
    train_dur: Union[int, float],
    val_dur: Union[int, float],
    test_dur: Union[int, float],
    max_iter: int = 5000,
) -> (list[int], list[int], list[int]):
    """Generate indices that split a dataset into separate
    training, validation, and test subsets.

    Finds indices that split (labels, durations) tuples
    into training, test, and validation sets of specified durations,
    with the set of unique labels
    in each dataset equal to the specified labelset.

    The durations of the datasets created
    using the returned indices will be
    *greater than* or equal to the durations specified.

    One split can be set to -1 to use the remaining recordings
    after meeting the target durations of the other splits.

    Parameters
    ----------
    durs : list
        Of durations of vocalizations.
    labels : list
        Of labels from vocalizations.
    labelset : set
        Of labels.
    train_dur : int, float
        Target duration for training set, in seconds.
    val_dur : int, float
        Target duration for validation set, in seconds.
    test_dur : int, float
        Target duration for test set, in seconds.
    max_iter : int
        Maximum number of iterations
        to attempt to find indices. Default is 5000.

    Returns
    -------
    train_inds, val_inds, test_inds : list
        Of int, the indices that will split dataset
        into training, validation, and test subsets.

    Notes
    -----
    This is a "brute force" algorithm that
    just randomly assigns indices to a set,
    and iterates until it finds some partition
    where each set has instances of all classes of label.
    Starts by ensuring that each label is represented
    in each set and then adds files to reach the required
    durations.
    """
    labelset = set(labelset)
    validate_labels(labels, labelset)

    sum_durs = math.fsum(durs)
    train_dur, val_dur, test_dur = validate_split_durations(
        train_dur, val_dur, test_dur, sum_durs
    )
    target_split_durs = {
        "train": float(train_dur),
        "val": float(val_dur),
        "test": float(test_dur),
    }

    if not len(durs) == len(labels):
        raise ValueError(
            "length of list of durations did not equal length of list of labels; "
            "should be same length since "
            "each duration of a vocalization corresponds to the labels from its annotations.\n"
            f"Length of durations: {len(durs)}. Length of labels: {len(labels)}"
        )

    active = [
        name for name, duration in target_split_durs.items() if duration != 0
    ]
    remainder = next(
        (name for name in active if target_split_durs[name] == -1), None
    )

    candidates = {}
    for label in sorted(labelset):
        inds = [i for i, row in enumerate(labels) if label in row]
        if len(inds) < len(active):
            raise ValueError(
                f"Label {label!r} occurs in {len(inds)} recordings, "
                f"too few for {len(active)} disjoint splits."
            )
        candidates[label] = inds

    for _ in range(max_iter):
        used = set()
        split_inds = {name: [] for name in target_split_durs}
        split_labelsets = {name: set() for name in active}

        # Reserve examples of every label, including for the remainder.
        for label, inds in candidates.items():
            label_inds = [i for i in inds if i not in used]
            random.shuffle(label_inds)
            for name in active:
                if label in split_labelsets[name]:
                    continue
                if not label_inds:
                    break
                ind = label_inds.pop()
                split_inds[name].append(ind)
                split_labelsets[name].update(labels[ind])
                used.add(ind)

        if any(split_labelsets[name] != labelset for name in active):
            continue

        totals = {
            name: math.fsum(durs[i] for i in split_inds[name])
            for name in active
        }
        pending = [
            name for name in active if totals[name] < target_split_durs[name]
        ]
        available = [i for i in range(len(labels)) if i not in used]
        random.shuffle(available)
        while pending and available:
            name = random.choice(pending)
            ind = available.pop()
            split_inds[name].append(ind)
            # Adding a NumPy float32 directly can round the running total
            # up by several recordings. Check the selected clips at the cutoff.
            totals[name] += float(durs[ind])
            target = target_split_durs[name]
            if totals[name] >= target or math.isclose(totals[name], target):
                totals[name] = math.fsum(durs[i] for i in split_inds[name])
                if totals[name] >= target:
                    pending.remove(name)

        if pending:
            continue

        # Only assign unused recordings once all fixed durations have been met.
        if remainder is not None:
            split_inds[remainder].extend(available)
        break
    else:
        raise ValueError(
            "Could not find subsets containing all labels and of sufficient "
            f"duration after {max_iter} iterations."
        )

    split_inds = {
        split_name: (inds if inds else None)
        for split_name, inds in split_inds.items()
    }

    return split_inds["train"], split_inds["val"], split_inds["test"]
