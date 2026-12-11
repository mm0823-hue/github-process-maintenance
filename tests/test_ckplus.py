from src.ckplus import assign_subject_splits, load_ckplus_catalog


def test_ckplus_archive_counts_match_verified_dataset():
    catalog = load_ckplus_catalog()
    stats = catalog.statistics()
    assert stats["subjects"] == 123
    assert stats["sequences"] == 593
    assert stats["images"] == 10708
    assert stats["expression_sequences"] == 327
    assert sum(stats["class_counts"].values()) == 327
    assert not stats["labeled_sequences_without_facs"]


def test_subject_splits_do_not_leak_identity():
    expressed = load_ckplus_catalog().expressed_sequences()
    splits = assign_subject_splits(expressed, seed=42)
    train = set(splits["train"])
    validation = set(splits["validation"])
    test = set(splits["test"])
    assert not train & validation
    assert not train & test
    assert not validation & test
    labeled_subjects = {item.subject for item in expressed if item.has_expression}
    assert len(labeled_subjects) == 118
    assert train | validation | test == labeled_subjects
