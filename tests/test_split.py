"""CLAUDE.md invariant 4: split by trajectory, never by position."""


def test_no_trajectory_on_both_sides(split):
    train, test = split
    train_ids = {t["traj_id"] for t in train}
    test_ids = {t["traj_id"] for t in test}
    assert train_ids.isdisjoint(test_ids)
    train_groups = {t["group_id"] for t in train}
    test_groups = {t["group_id"] for t in test}
    assert train_groups.isdisjoint(test_groups)


def test_split_is_a_partition(corpus, split):
    train, test = split
    assert len(train) + len(test) == len(corpus)
    assert len(test) > 0 and len(train) > 0


def test_pair_members_stay_together(split):
    train, test = split
    for side in (train, test):
        ids = {t["traj_id"] for t in side}
        for t in side:
            if t["meta"]["pair_template"] is not None:
                partner = t["group_id"] + ("b" if t["traj_id"].endswith("a") else "a")
                assert partner in ids, (
                    f"pair member {t['traj_id']} split from partner {partner}"
                )
