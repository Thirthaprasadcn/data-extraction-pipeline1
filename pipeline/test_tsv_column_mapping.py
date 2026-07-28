from pipeline.tsv_extractor import TSV_COLUMNS, _merge_tsv, parse_tsv


def test_merge_remaps_reordered_named_columns_to_canonical_order():
    reordered = list(reversed(TSV_COLUMNS))
    values = {name: f"value:{name}" for name in TSV_COLUMNS}
    text = "\t".join(reordered) + "\n" + "\t".join(values[name] for name in reordered)

    rows = parse_tsv(_merge_tsv([text]))

    assert rows[0] == TSV_COLUMNS
    assert rows[1] == [values[name] for name in TSV_COLUMNS]


def test_merge_drops_ragged_named_rows_instead_of_shifting_values():
    text = "\t".join(TSV_COLUMNS) + "\n" + "\t".join(["x"] * (len(TSV_COLUMNS) - 1))

    assert parse_tsv(_merge_tsv([text])) == [TSV_COLUMNS]
