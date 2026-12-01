"""`clearcal` — CASA's `casatasks.clearcal` semantics matrix.

Rules pinned to the CASA sources (see `crates/casacure/src/clearcal.rs`'s
module docs for the line-level provenance):

* `CORRECTED_DATA` missing → the scratch columns are created (`MODEL_DATA`
  only with `addmodel=True`) and initialised over the whole dataset;
  `field`/`intent` are ignored (`selection_ignored` in the report).
* `CORRECTED_DATA` present → `CORRECTED_DATA` is reset to `DATA` and
  `MODEL_DATA` (if present) to unity on the selected rows only.  With
  `addmodel=True`, a missing `MODEL_DATA` is created and filled whole.
* Unity = 1.0 in every correlation but the cross-hands (CORR_TYPE 6/7/10/11:
  RL, LR, XY, YX), which are 0.0 (`VisSetUtil::initScrCols`).
* The on-the-fly model keywords (`definedmodel_field_<id>` and the model keys
  they name) are removed on the reset path and when `MODEL_DATA` is created
  (`initcalset(1)` / `addScrCols(addModel)`).

Run:
    PYTHONPATH=tests/shim python -m pytest tests/test_clearcal.py -q

Real python-casacore runs in subprocesses without ``tests/shim`` on the path
(the shim stands in for it); tests needing it are skipped when it is not
installed.
"""

import json
import os
import subprocess
import sys

import numpy as np
import pytest

import casacure.tables as ct

NROW = 6
NCHAN = 4
NCORR = 2


def _fill(path, rows):
    t = ct.table(path, readonly=False, ack=False)
    t.addrows(len(next(iter(rows.values()))))
    for name, vals in rows.items():
        t.putcol(name, vals)
    t.close()


@pytest.fixture
def ms(tmp_path):
    """A minimal MS: DATA (nchan, ncorr), two fields (srcA/srcB), two STATE
    rows (OBSERVE_TARGET / CALIBRATE_BANDPASS), XX/YY polarization, and
    `NROW` rows over fields [0,0,0,1,1,1] and states [0,0,1,1,0,1]."""
    return _make_ms(str(tmp_path / "t.ms"), NCORR, [[9, 12]])


@pytest.fixture
def ms4(tmp_path):
    """The same MS with full-Stokes correlations (CORR_TYPE [9,10,11,12])."""
    return _make_ms(str(tmp_path / "t4.ms"), 4, [[9, 10, 11, 12]])


def _make_ms(p, ncorr, corr_types):
    data_desc = {
        "DATA": {
            "valueType": "complex",
            "dataManagerType": "TiledColumnStMan",
            "dataManagerGroup": "DATA_GROUP",
            "option": 4,
            "maxlen": 0,
            "comment": "The data column",
            "ndim": 2,
            "shape": [NCHAN, ncorr],
            "_c_order": True,
            "keywords": {},
        }
    }
    ct.default_ms(p, tabdesc=data_desc)

    _fill(p + "/SPECTRAL_WINDOW", {
        "NUM_CHAN": [NCHAN],
        "CHAN_FREQ": np.arange(NCHAN).reshape(1, NCHAN) * 1e6,
        "CHAN_WIDTH": np.ones((1, NCHAN)),
    })
    _fill(p + "/FIELD", {
        "NAME": ["srcA", "srcB"],
        "PHASE_DIR": np.zeros((2, 1, 1)),
        "DELAY_DIR": np.zeros((2, 1, 1)),
        "REFERENCE_DIR": np.zeros((2, 1, 1)),
    })
    _fill(p + "/STATE", {"OBS_MODE": ["OBSERVE_TARGET", "CALIBRATE_BANDPASS"]})
    _fill(p + "/POLARIZATION", {
        "NUM_CORR": [ncorr],
        "CORR_TYPE": np.array(corr_types),
        "CORR_PRODUCT": np.zeros((len(corr_types), ncorr, 2), dtype=np.int32),
    })
    _fill(p + "/DATA_DESCRIPTION", {
        "SPECTRAL_WINDOW_ID": [0],
        "POLARIZATION_ID": [0],
    })
    _fill(p + "/ANTENNA", {"NAME": ["a0", "a1"], "POSITION": np.zeros((2, 3))})

    # Distinct values per sample so a copy cannot pass by accident.
    data = np.arange(NROW * NCHAN * ncorr, dtype=np.float32).reshape(
        NROW, NCHAN, ncorr
    )
    data = (data + 1j * data).astype(np.complex64)
    t = ct.table(p, readonly=False, ack=False)
    t.addrows(NROW)
    t.putcol("DATA", data)
    t.putcol("FIELD_ID", np.array([0, 0, 0, 1, 1, 1], dtype=np.int32))
    t.putcol("STATE_ID", np.array([0, 0, 1, 1, 0, 1], dtype=np.int32))
    t.putcol("DATA_DESC_ID", np.zeros(NROW, dtype=np.int32))
    t.close()
    return p


def _cols(p):
    t = ct.table(p, ack=False)
    try:
        cols = {n: t.getcol(n) for n in ["DATA", "CORRECTED_DATA", "MODEL_DATA"]
                if n in t.colnames()}
    finally:
        t.close()
    return cols


# ---------------------------------------------------------------------------
# Create path (no CORRECTED_DATA): create + initialise the whole dataset
# ---------------------------------------------------------------------------

def test_create_with_addmodel(ms):
    rep = ct.clearcal(ms, addmodel=True)
    assert rep["added"] == ["CORRECTED_DATA", "MODEL_DATA"]
    assert rep["initialized_rows"] == NROW
    assert not rep["selection_ignored"]
    cols = _cols(ms)
    assert np.array_equal(cols["CORRECTED_DATA"], cols["DATA"])
    # XX, YY (CORR_TYPE [9, 12]): unity in both correlations.
    assert np.array_equal(
        cols["MODEL_DATA"], np.ones((NROW, NCHAN, NCORR), dtype=np.complex64))


def test_create_without_addmodel(ms):
    rep = ct.clearcal(ms)
    assert rep["added"] == ["CORRECTED_DATA"]
    cols = _cols(ms)
    assert "MODEL_DATA" not in cols
    assert np.array_equal(cols["CORRECTED_DATA"], cols["DATA"])


def test_created_columns_clone_data_descriptor(ms):
    # Clone fidelity: the scratch columns carry DATA's descriptor (CASA's
    # TableCopy::cloneColumnTyped), including an unconstrained ndim -- a
    # variable-shape DATA must not turn its clones into scalar columns
    # (dask-ms drops those, and --msout then loses the scratch columns).
    ct.clearcal(ms, addmodel=True)
    t = ct.table(ms, ack=False)
    data_desc = t.getcoldesc("DATA")
    corr_desc = t.getcoldesc("CORRECTED_DATA")
    t.close()
    for key in ("valueType", "ndim", "shape", "option"):
        assert corr_desc.get(key) == data_desc.get(key), key


def test_var_shape_data_clones_keep_ndim(tmp_path):
    # The unconstrained-ndim regression: cloning a variable-shape DATA kept
    # ndim = -1 through getcoldesc, or the clones came out as scalar columns
    # (ndim 0) and dask-ms dropped them from the dataset.
    p = str(tmp_path / "var.ms")
    data_desc = {
        "DATA": {
            "valueType": "complex",
            "dataManagerType": "TiledShapeStMan",
            "dataManagerGroup": "DATA_GROUP",
            "option": 0,
            "maxlen": 0,
            "comment": "The data column",
            "ndim": -1,
            "keywords": {},
        }
    }
    ct.default_ms(p, tabdesc=data_desc)
    t = ct.table(p, readonly=False, ack=False)
    t.addrows(2)
    t.putcol("DATA", np.ones((2, 3, 2), dtype=np.complex64))
    t.close()

    ct.clearcal(p, addmodel=True)
    t = ct.table(p, ack=False)
    try:
        assert t.getcoldesc("DATA")["ndim"] == -1
        assert t.getcoldesc("CORRECTED_DATA")["ndim"] == -1
        assert t.getcoldesc("MODEL_DATA")["ndim"] == -1
        assert np.array_equal(t.getcol("CORRECTED_DATA"), t.getcol("DATA"))
    finally:
        t.close()


def test_var_shape_multi_chunk_fill(tmp_path):
    # More rows than one clearcal chunk (1024 rows for an unconstrained
    # column), so the scratch columns are filled across several chunk
    # flushes: a column added to a non-empty table used to die on the first
    # flush -- the not-yet-written rows arrive as empty default cells and
    # the tile writer rejects mixed cell sizes.
    nrow = 2500
    p = str(tmp_path / "varbig.ms")
    data_desc = {
        "DATA": {
            "valueType": "complex",
            "dataManagerType": "TiledShapeStMan",
            "dataManagerGroup": "DATA_GROUP",
            "option": 0,
            "maxlen": 0,
            "comment": "The data column",
            "ndim": -1,
            "keywords": {},
        }
    }
    ct.default_ms(p, tabdesc=data_desc)
    data = np.arange(nrow * 3 * 2, dtype=np.float32).reshape(nrow, 3, 2)
    data = (data + 1j * data).astype(np.complex64)
    t = ct.table(p, readonly=False, ack=False)
    t.addrows(nrow)
    t.putcol("DATA", data)
    t.close()

    rep = ct.clearcal(p, addmodel=True)
    assert rep["initialized_rows"] == nrow
    t = ct.table(p, ack=False)
    try:
        assert np.array_equal(t.getcol("CORRECTED_DATA"), data)
        assert np.all(t.getcol("MODEL_DATA") == 1)
    finally:
        t.close()


def test_create_ignores_selection(ms):
    rep = ct.clearcal(ms, addmodel=True, field="srcB", intent="*NO_MATCH*")
    assert rep["selection_ignored"]
    assert rep["initialized_rows"] == NROW
    cols = _cols(ms)
    assert np.array_equal(cols["CORRECTED_DATA"], cols["DATA"])


def test_create_on_zero_rows(tmp_path):
    p = str(tmp_path / "empty.ms")
    data_desc = {
        "DATA": {"valueType": "complex", "dataManagerType": "TiledColumnStMan",
                 "dataManagerGroup": "DATA_GROUP", "option": 4, "maxlen": 0,
                 "comment": "The data column", "ndim": 2,
                 "shape": [NCHAN, NCORR], "_c_order": True, "keywords": {}}
    }
    ct.default_ms(p, tabdesc=data_desc)
    rep = ct.clearcal(p, addmodel=True)
    assert rep["added"] == ["CORRECTED_DATA", "MODEL_DATA"]
    assert rep["initialized_rows"] == 0
    t = ct.table(p, ack=False)
    assert t.nrows() == 0
    t.close()


# ---------------------------------------------------------------------------
# Unity fill: cross-hands zeroed (initScrCols)
# ---------------------------------------------------------------------------

def test_model_unity_cross_hands_zeroed(ms4):
    ct.clearcal(ms4, addmodel=True)
    cols = _cols(ms4)
    want = np.zeros((NROW, NCHAN, 4), dtype=np.complex64)
    want[:, :, 0] = 1  # XX
    want[:, :, 3] = 1  # YY
    assert np.array_equal(cols["MODEL_DATA"], want)


# ---------------------------------------------------------------------------
# Reset path (CORRECTED_DATA present): selection-scoped
# ---------------------------------------------------------------------------

def _garbage(ms):
    t = ct.table(ms, readonly=False, ack=False)
    g = np.full((NROW, NCHAN, NCORR), 42 + 42j, dtype=np.complex64)
    t.putcol("CORRECTED_DATA", g)
    if "MODEL_DATA" in t.colnames():
        t.putcol("MODEL_DATA", g)
    t.close()


def test_reset_resets_both_columns(ms):
    ct.clearcal(ms, addmodel=True)
    _garbage(ms)
    rep = ct.clearcal(ms)
    assert rep["added"] == []
    assert rep["initialized_rows"] == NROW
    cols = _cols(ms)
    assert np.array_equal(cols["CORRECTED_DATA"], cols["DATA"])
    assert np.array_equal(
        cols["MODEL_DATA"], np.ones((NROW, NCHAN, NCORR), dtype=np.complex64))


def test_reset_model_without_addmodel(ms):
    # MODEL_DATA present: clearcal resets it to unity even without addmodel.
    ct.clearcal(ms, addmodel=True)
    _garbage(ms)
    ct.clearcal(ms, addmodel=False)
    cols = _cols(ms)
    assert np.all(cols["MODEL_DATA"] == 1)


def test_reset_field_selection(ms):
    ct.clearcal(ms, addmodel=True)
    _garbage(ms)
    rep = ct.clearcal(ms, field="srcB")
    assert rep["initialized_rows"] == 3
    cols = _cols(ms)
    assert np.array_equal(cols["CORRECTED_DATA"][3:], cols["DATA"][3:])
    assert np.all(cols["CORRECTED_DATA"][:3] == 42 + 42j)
    assert np.all(cols["MODEL_DATA"][3:] == 1)
    assert np.all(cols["MODEL_DATA"][:3] == 42 + 42j)


def test_reset_field_selection_by_id_and_name(ms):
    ct.clearcal(ms, addmodel=True)
    _garbage(ms)
    ct.clearcal(ms, field="1,srcA")
    cols = _cols(ms)
    assert np.array_equal(cols["CORRECTED_DATA"], cols["DATA"])


def test_reset_intent_selection(ms):
    ct.clearcal(ms, addmodel=True)
    _garbage(ms)
    # STATE_ID 1 (CALIBRATE_BANDPASS) at rows 2, 3, 5.
    rep = ct.clearcal(ms, intent="*BANDPASS*")
    assert rep["initialized_rows"] == 3
    cols = _cols(ms)
    for r in [2, 3, 5]:
        assert np.array_equal(cols["CORRECTED_DATA"][r], cols["DATA"][r])
    for r in [0, 1, 4]:
        assert np.all(cols["CORRECTED_DATA"][r] == 42 + 42j)


def test_reset_intent_is_case_insensitive(ms):
    ct.clearcal(ms, addmodel=True)
    _garbage(ms)
    rep = ct.clearcal(ms, intent="*bandpass*")
    assert rep["initialized_rows"] == 3


def test_reset_field_and_intent_intersect(ms):
    ct.clearcal(ms, addmodel=True)
    _garbage(ms)
    # field=srcB (rows 3..5) AND *BANDPASS* (rows 2, 3, 5) -> rows 3, 5.
    rep = ct.clearcal(ms, field="srcB", intent="*BANDPASS*")
    assert rep["initialized_rows"] == 2
    cols = _cols(ms)
    assert np.array_equal(cols["CORRECTED_DATA"][3], cols["DATA"][3])
    assert np.array_equal(cols["CORRECTED_DATA"][5], cols["DATA"][5])
    assert np.all(cols["CORRECTED_DATA"][2] == 42 + 42j)


def test_reset_no_matching_rows_is_a_no_op(ms):
    ct.clearcal(ms, addmodel=True)
    _garbage(ms)
    rep = ct.clearcal(ms, intent="*NO_MATCH*")
    assert rep["initialized_rows"] == 0
    cols = _cols(ms)
    assert np.all(cols["CORRECTED_DATA"] == 42 + 42j)


def test_reset_is_idempotent(ms):
    ct.clearcal(ms, addmodel=True)
    ct.clearcal(ms)
    ct.clearcal(ms, field="srcA")
    cols = _cols(ms)
    assert np.array_equal(cols["CORRECTED_DATA"], cols["DATA"])


# ---------------------------------------------------------------------------
# The mixed case: CORRECTED_DATA present, MODEL_DATA missing, addmodel=True
# (CASA: MODEL_DATA created + initialised whole; CORRECTED reset on the
# selection)
# ---------------------------------------------------------------------------

def test_mixed_creates_model_whole(ms):
    ct.clearcal(ms)                     # CORRECTED_DATA only
    _garbage(ms)
    rep = ct.clearcal(ms, addmodel=True, field="srcB")
    assert rep["added"] == ["MODEL_DATA"]
    cols = _cols(ms)
    assert np.all(cols["MODEL_DATA"] == 1)              # whole column
    assert np.all(cols["CORRECTED_DATA"][:3] == 42 + 42j)  # selection only
    assert np.array_equal(cols["CORRECTED_DATA"][3:], cols["DATA"][3:])


# ---------------------------------------------------------------------------
# On-the-fly model keywords (initcalset(1) / remOTFModel)
# ---------------------------------------------------------------------------

def _put_model_keywords(ms):
    t = ct.table(ms, readonly=False, ack=False)
    t.putkeyword("definedmodel_field_0", "MODEL_KEY0")
    t.putkeyword("MODEL_KEY0", 3)
    t.putkeyword("KEEP_ME", 7)
    t.close()


def _keyword_names(ms):
    t = ct.table(ms, ack=False)
    try:
        return sorted(t.getkeywords().keys())
    finally:
        t.close()


def test_otf_keywords_cleared_on_reset(ms):
    ct.clearcal(ms, addmodel=True)
    _put_model_keywords(ms)
    rep = ct.clearcal(ms)
    assert rep["cleared_model_keywords"] == ["definedmodel_field_0", "MODEL_KEY0"]
    names = _keyword_names(ms)
    assert "KEEP_ME" in names
    assert "MODEL_KEY0" not in names
    assert "definedmodel_field_0" not in names


def test_otf_keywords_cleared_on_create_with_addmodel(ms):
    _put_model_keywords(ms)
    rep = ct.clearcal(ms, addmodel=True)
    assert len(rep["cleared_model_keywords"]) == 2


def test_otf_keywords_kept_on_create_without_addmodel(ms):
    # CASA: addScrCols(addModel=false) leaves the OTF model keywords alone.
    _put_model_keywords(ms)
    rep = ct.clearcal(ms, addmodel=False)
    assert rep["cleared_model_keywords"] == []
    assert "MODEL_KEY0" in _keyword_names(ms)


# ---------------------------------------------------------------------------
# Errors
# ---------------------------------------------------------------------------

def test_error_on_missing_data(tmp_path):
    p = str(tmp_path / "nodata.ms")
    ct.default_ms(p)
    with pytest.raises(Exception):
        ct.clearcal(p, addmodel=True)


def test_error_on_bad_selection_reset_only(ms):
    ct.clearcal(ms, addmodel=True)
    with pytest.raises(Exception):
        ct.clearcal(ms, field="nosuchfield")
    with pytest.raises(Exception):
        ct.clearcal(ms, field="99")


# ---------------------------------------------------------------------------
# Cross-implementation gate: real python-casacore reads the result
# ---------------------------------------------------------------------------

def _real_casacore_env():
    env = dict(os.environ)
    env.pop("PYTHONPATH", None)  # drop tests/shim: real python-casacore
    return env


def _real_casacore_available():
    r = subprocess.run(
        [sys.executable, "-c", "import casacore.tables"],
        env=_real_casacore_env(),
        capture_output=True,
    )
    return r.returncode == 0


@pytest.mark.skipif(
    not _real_casacore_available(),
    reason="real python-casacore is not installed",
)
def test_real_casacore_reads_clearcal_result(ms):
    ct.clearcal(ms, addmodel=True)
    code = (
        "import json, sys, numpy as np\n"
        "import casacore.tables as pt\n"
        "t = pt.table(sys.argv[1], ack=False)\n"
        "d = t.getcol('DATA'); c = t.getcol('CORRECTED_DATA')\n"
        "m = t.getcol('MODEL_DATA')\n"
        "print(json.dumps({'corr_eq_data': bool(np.array_equal(c, d)),"
        " 'model_all_one': bool(np.all(m == 1))}))\n"
    )
    r = subprocess.run(
        [sys.executable, "-c", code, ms],
        env=_real_casacore_env(),
        capture_output=True,
        text=True,
    )
    assert r.returncode == 0, r.stderr
    out = json.loads(r.stdout.strip().splitlines()[-1])
    assert out == {"corr_eq_data": True, "model_all_one": True}
