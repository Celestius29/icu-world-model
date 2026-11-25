"""Unit tests for preprocessing: shapes, masks, binning rules, cleaning, splits."""
import json
from pathlib import Path

import numpy as np
import pytest
import yaml

from icuwm.data.binning import bin_hourly, time_since_last_obs
from icuwm.data.cleaning import clean_static, clean_timeseries
from icuwm.data.parse import parse_set
from icuwm.data.pipeline import run
from icuwm.data.variables import STATIC_PARAMS, TIME_VARYING, VAR_INDEX

RULES = yaml.safe_load(open(Path(__file__).parents[1] / "configs" / "cleaning.yaml"))

PATIENTS = {
    1001: """Time,Parameter,Value
00:00,RecordID,1001
00:00,Age,54
00:00,Gender,0
00:00,Height,-1
00:00,ICUType,4
00:00,Weight,80
00:00,pH,7.40
00:07,HR,70
00:40,HR,80
00:50,Urine,100
00:55,Urine,50
02:10,Weight,81
05:00,pH,735
48:00,HR,90
""",
    1002: """Time,Parameter,Value
00:00,RecordID,1002
00:00,Age,70
00:00,Gender,1
00:00,Height,175
00:00,ICUType,2
00:00,Weight,-1
01:30,MechVent,1
01:45,MechVent,1
03:00,HR,0
03:00,Temp,-17.8
""",
    1003: """Time,Parameter,Value
00:00,RecordID,1003
00:00,Age,33
00:00,Gender,1
00:00,Height,462.3
00:00,ICUType,1
00:00,Weight,65
10:00,Glucose,120
""",
}


def _write(dirpath: Path, patients: dict) -> None:
    dirpath.mkdir(parents=True, exist_ok=True)
    for rid, txt in patients.items():
        (dirpath / f"{rid}.txt").write_text(txt)


@pytest.fixture
def parsed(tmp_path):
    _write(tmp_path / "set", PATIENTS)
    static, long = parse_set(tmp_path / "set")
    static, _ = clean_static(static, RULES["static"])
    long, log = clean_timeseries(long, RULES["time_varying"])
    ids = static.index.to_numpy()
    values, mask = bin_hourly(long, ids)
    return static, long, ids, values, mask, log


def test_shapes(parsed):
    _, _, ids, values, mask, _ = parsed
    assert values.shape == mask.shape == (3, 48, 37)
    assert time_since_last_obs(mask).shape == (3, 48, 37)
    assert set(np.unique(mask)) <= {0.0, 1.0}
    assert np.all(values[mask == 0] == 0)


def test_mask_matches_observations(parsed):
    _, _, ids, values, mask, _ = parsed
    r = {rid: i for i, rid in enumerate(ids)}
    hr, ur, ph, wt = VAR_INDEX["HR"], VAR_INDEX["Urine"], VAR_INDEX["pH"], VAR_INDEX["Weight"]
    # patient 1001: HR at hour 0 and 48:00 -> bin 47; Urine hour 0; pH hour 0; Weight hour 2
    expected = {(0, hr), (47, hr), (0, ur), (0, ph), (2, wt)}
    got = {(t, d) for t, d in zip(*np.nonzero(mask[r[1001]]))}
    assert got == expected
    # patient 1003: only Glucose at hour 10
    assert mask[r[1003]].sum() == 1 and mask[r[1003], 10, VAR_INDEX["Glucose"]] == 1


def test_binning_aggregation(parsed):
    _, _, ids, values, mask, _ = parsed
    r = {rid: i for i, rid in enumerate(ids)}
    assert values[r[1001], 0, VAR_INDEX["HR"]] == pytest.approx(75.0)      # mean of 70, 80
    assert values[r[1001], 0, VAR_INDEX["Urine"]] == pytest.approx(150.0)  # sum of 100, 50
    assert values[r[1001], 47, VAR_INDEX["HR"]] == pytest.approx(90.0)     # 48:00 -> bin 47
    assert values[r[1002], 1, VAR_INDEX["MechVent"]] == 1.0                # max


def test_delta_resets_at_observation(parsed):
    _, _, ids, _, mask, _ = parsed
    delta = time_since_last_obs(mask)
    i, hr = list(ids).index(1001), VAR_INDEX["HR"]
    assert delta[i, 0, hr] == 0
    assert delta[i, 1, hr] == 1 and delta[i, 46, hr] == 46
    assert delta[i, 47, hr] == 0
    j, glu = list(ids).index(1003), VAR_INDEX["Glucose"]
    assert delta[j, 0, glu] == 1 and delta[j, 9, glu] == 10 and delta[j, 10, glu] == 0


def test_cleaning_rules(parsed):
    static, long, ids, values, mask, log = parsed
    r = {rid: i for i, rid in enumerate(ids)}
    # static: -1 -> missing; Height 462.3 out of range -> missing
    assert np.isnan(static.loc[1001, "Height"])
    assert np.isnan(static.loc[1002, "Weight"])
    assert np.isnan(static.loc[1003, "Height"])
    assert static.loc[1001, "Weight"] == 80  # first 00:00 Weight is static
    # later Weight row is time-varying, static 00:00 Weight is not
    w = long[(long.record_id == 1001) & (long.param == "Weight")]
    assert list(w.value) == [81]
    # pH 735 dropped, pH 7.40 at 00:00 kept as time-varying
    assert mask[r[1001], 5, VAR_INDEX["pH"]] == 0
    assert values[r[1001], 0, VAR_INDEX["pH"]] == pytest.approx(7.40)
    # HR 0 and Temp -17.8 dropped
    assert mask[r[1002], 3, VAR_INDEX["HR"]] == 0
    assert mask[r[1002], 3, VAR_INDEX["Temp"]] == 0
    rules = {(e["variable"], e["rule"].split("[")[0]) for e in log}
    assert ("pH", "out_of_range") in rules and ("HR", "zero_to_missing") in rules


def _make_dataset(root: Path, offset: int, n: int) -> None:
    pats, rows = {}, ["RecordID,SAPS-I,SOFA,Length_of_stay,Survival,In-hospital_death"]
    for k in range(n):
        rid = offset + k
        pats[rid] = (f"Time,Parameter,Value\n00:00,RecordID,{rid}\n00:00,Age,{40 + k}\n"
                     f"00:00,Gender,{k % 2}\n00:00,Height,170\n00:00,ICUType,{1 + k % 4}\n"
                     f"00:00,Weight,{70 + k}\n00:30,HR,{60 + 5 * k}\n25:00,HR,{70 + k}\n")
        rows.append(f"{rid},10,5,8,-1,{k % 2}")
    name = "a" if offset < 5000 else "b"
    _write(root / f"set-{name}", pats)
    (root / f"Outcomes-{name}.txt").write_text("\n".join(rows) + "\n")


def test_pipeline_splits_and_train_only_normalisation(tmp_path):
    _make_dataset(tmp_path, 1000, 8)
    _make_dataset(tmp_path, 9000, 4)
    cfg = {"data_root": str(tmp_path), "out_dir": str(tmp_path / "out"),
           "cleaning": str(Path(__file__).parents[1] / "configs" / "cleaning.yaml"),
           "val_frac": 0.5, "seed": 0, "log_vars": ["Urine"]}
    arrays = run(cfg)
    tr, va, te = (set(arrays[s]["record_id"]) for s in ("train", "val", "test"))
    assert not (tr & va) and not (tr & te) and not (va & te)
    assert len(tr) == 4 and len(va) == 4 and te == set(range(9000, 9004))
    assert arrays["train"]["y_death"].mean() == 0.5  # stratified
    for s in ("train", "val", "test"):
        assert arrays[s]["values"].shape == (len(arrays[s]["record_id"]), 48, 37)
        assert arrays[s]["static"].shape[1] == 12
    # normalisation stats must equal those of train observations only
    stats = json.load(open(tmp_path / "out" / "norm_stats.json"))
    hr = VAR_INDEX["HR"]
    m = arrays["train"]["mask"][..., hr] > 0
    obs = arrays["train"]["values_raw"][..., hr][m]
    assert stats["mean"][hr] == pytest.approx(obs.mean(), rel=1e-5)
    assert stats["std"][hr] == pytest.approx(obs.std(), rel=1e-5)
    assert len(STATIC_PARAMS) == 5 and len(TIME_VARYING) == 37
