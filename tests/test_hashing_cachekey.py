from aa_affinity.utils.hashing import canonical_params_json, compute_run_id


def test_canonical_params_json_stable():
    p1 = {"b": 2, "a": 1}
    p2 = {"a": 1, "b": 2}
    assert canonical_params_json(p1) == canonical_params_json(p2)


def test_run_id_deterministic():
    r = b"ATOM 1\n"
    l = b"ATOM 2\n"
    params = canonical_params_json({"x": 1})
    assert compute_run_id(r, l, params) == compute_run_id(r, l, params)
