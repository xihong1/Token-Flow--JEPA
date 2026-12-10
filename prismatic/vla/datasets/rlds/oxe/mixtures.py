"""The released JEPA-WAM LIBERO training mixture."""

from prismatic.vla.datasets.rlds.oxe.configs import LIBERO_DATASETS

OXE_NAMED_MIXTURES = {
    "libero_4_task_suites_no_noops": [(name, 1.0) for name in LIBERO_DATASETS],
    # Subset mixtures for machines where only part of the RLDS download is available.
    "libero_goal_10_no_noops": [("libero_goal_no_noops", 1.0), ("libero_10_no_noops", 1.0)],
    "libero_goal_no_noops": [("libero_goal_no_noops", 1.0)],
    "libero_10_no_noops": [("libero_10_no_noops", 1.0)],
    # Temporary partial dataset for the offline machine (29/32 libero_10 shards).
    "libero_10_partial_no_noops": [("libero_10_partial_no_noops", 1.0)],
}
