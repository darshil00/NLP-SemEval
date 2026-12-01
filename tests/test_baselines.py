from dico.baselines import overlap_features


def test_overlap_features_are_direction_sensitive():
    f = overlap_features("Conservatives", "Conservative opposition")
    r = overlap_features("Conservative opposition", "Conservatives")
    assert f != r
    assert f[0] == r[1] and f[1] == r[0]  # lengths swap with direction
