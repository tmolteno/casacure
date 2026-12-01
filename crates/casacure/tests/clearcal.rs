//! `clearcal` on an MS fixture: the CASA semantics matrix at the Rust API.
//!
//! The Python matrix (`tests/test_clearcal.py`) covers the same rules
//! through the binding, with numpy assertions and a real python-casacore
//! cross-check; these tests pin the Rust entry point that `killms-core`
//! style callers use.
//!
//! Run: `cargo test --release -p casacure --test clearcal`

#[path = "../src/testdir.rs"]
#[allow(dead_code)]
mod testdir;

use std::path::Path;

use casacure::clearcal::{clear_model_keywords_only, clearcal};
use casacure::record::{ArrayData, ArrayValue, RecordValue};
use casacure::{ms, Table, WritableTable};

const NROW: u64 = 6;
const NCHAN: u32 = 4;
const NCORR: u32 = 2;

fn temp_dir(tag: &str) -> testdir::TestDir {
    testdir::TestDir::new(format!("casacure-clearcal-{tag}-{}", std::process::id()))
}

fn put(t: &mut WritableTable, name: &str, vals: Vec<RecordValue>) {
    let idx = t
        .desc()
        .columns
        .iter()
        .position(|c| c.name == name)
        .unwrap_or_else(|| panic!("column {name}"));
    t.putcol(idx, 0, &vals).expect("putcol");
}

fn ints(name: &str, vals: &[i64]) -> Vec<RecordValue> {
    let _ = name;
    vals.iter().map(|&v| RecordValue::Int(v as i32)).collect()
}

/// A small MS: DATA (nchan, ncorr), FIELD (2 rows), STATE (2 rows),
/// POLARIZATION (XX, YY), DATA_DESCRIPTION, and `NROW` main rows over
/// fields `[0, 0, 0, 1, 1, 1]` and states `[0, 0, 1, 1, 0, 1]`.
fn make_ms(path: &Path, data: &[(f32, f32)]) {
    let data_desc = format!(
        r#"{{"DATA":{{"valueType":"complex","dataManagerType":"TiledColumnStMan","dataManagerGroup":"DATA_GROUP","option":4,"maxlen":0,"comment":"The data column","ndim":2,"shape":[{NCHAN},{NCORR}],"_c_order":true,"keywords":{{}}}}}}"#
    );
    ms::default_ms(path, Some(&data_desc), None).expect("default_ms");

    // FIELD: two named fields.
    {
        let (_r, mut t) = WritableTable::open_for_update(path.join("FIELD")).expect("field");
        t.addrows(2);
        put(
            &mut t,
            "NAME",
            vec![
                RecordValue::String("srcA".into()),
                RecordValue::String("srcB".into()),
            ],
        );
        t.flush().expect("flush");
    }
    // STATE: two obs modes.
    {
        let (_r, mut t) = WritableTable::open_for_update(path.join("STATE")).expect("state");
        t.addrows(2);
        put(
            &mut t,
            "OBS_MODE",
            vec![
                RecordValue::String("OBSERVE_TARGET".into()),
                RecordValue::String("CALIBRATE_BANDPASS".into()),
            ],
        );
        t.flush().expect("flush");
    }
    // POLARIZATION: one row, XX/YY.
    {
        let (_r, mut t) = WritableTable::open_for_update(path.join("POLARIZATION")).expect("pol");
        t.addrows(1);
        put(
            &mut t,
            "CORR_TYPE",
            vec![RecordValue::Array(ArrayValue {
                shape: vec![1, NCORR],
                data: ArrayData::Int(vec![9, 12]),
            })],
        );
        t.flush().expect("flush");
    }
    // DATA_DESCRIPTION: one row -> POLARIZATION_ID 0.
    {
        let (_r, mut t) =
            WritableTable::open_for_update(path.join("DATA_DESCRIPTION")).expect("dd");
        t.addrows(1);
        put(&mut t, "POLARIZATION_ID", ints("POLARIZATION_ID", &[0]));
        t.flush().expect("flush");
    }
    // Main table rows.
    {
        let (_r, mut t) = WritableTable::open_for_update(path).expect("main");
        t.addrows(NROW);
        let data_idx = t
            .desc()
            .columns
            .iter()
            .position(|c| c.name == "DATA")
            .expect("DATA");
        for r in 0..NROW {
            t.putcell(
                data_idx,
                r,
                RecordValue::Array(ArrayValue {
                    shape: vec![NCHAN, NCORR],
                    data: ArrayData::Complex(
                        data[(r as usize * NCHAN as usize * NCORR as usize)
                            ..((r as usize + 1) * NCHAN as usize * NCORR as usize)]
                            .to_vec(),
                    ),
                }),
            )
            .expect("putcell");
        }
        put(&mut t, "FIELD_ID", ints("FIELD_ID", &[0, 0, 0, 1, 1, 1]));
        put(&mut t, "STATE_ID", ints("STATE_ID", &[0, 0, 1, 1, 0, 1]));
        put(&mut t, "DATA_DESC_ID", ints("DATA_DESC_ID", &[0; 6]));
        t.flush().expect("flush");
    }
}

/// Distinct sample values so a copy cannot pass by accident: value at
/// flat index `i` of row `r` is `(r * 100 + i, 0)`.
fn sample_data() -> Vec<(f32, f32)> {
    let per_row = NCHAN as usize * NCORR as usize;
    (0..NROW as usize * per_row)
        .map(|i| ((i / per_row * 100 + i % per_row) as f32, 0.0))
        .collect()
}

fn read_col(path: &Path, name: &str) -> Vec<RecordValue> {
    let t = Table::open(path, false).expect("open");
    let idx = t.colnames().iter().position(|n| n == name).expect(name);
    t.getcol(idx, 0, t.nrows()).expect("getcol")
}

fn complex_cells(vals: &[RecordValue]) -> Vec<Vec<(f32, f32)>> {
    vals.iter()
        .map(|v| match v {
            RecordValue::Array(a) => match &a.data {
                ArrayData::Complex(xs) => xs.clone(),
                other => panic!("not complex: {other:?}"),
            },
            other => panic!("not array: {other:?}"),
        })
        .collect()
}

#[test]
fn create_adds_and_initialises_both_columns() {
    let dir = temp_dir("clearcal_create");
    let path = dir.join("t.ms");
    let data = sample_data();
    make_ms(&path, &data);

    let rep = clearcal(&path, true, "", "").expect("clearcal");
    assert_eq!(rep.added, vec!["CORRECTED_DATA", "MODEL_DATA"]);
    assert_eq!(rep.initialized_rows, NROW);
    assert!(!rep.selection_ignored);
    assert!(rep.cleared_model_keywords.is_empty());

    let corr = complex_cells(&read_col(&path, "CORRECTED_DATA"));
    let model = complex_cells(&read_col(&path, "MODEL_DATA"));
    let per_row = NCHAN as usize * NCORR as usize;
    for r in 0..NROW as usize {
        assert_eq!(corr[r], data[r * per_row..(r + 1) * per_row]);
        // XX, YY (CORR_TYPE [9, 12]) are both parallel hands: unity.
        assert_eq!(model[r], vec![(1.0, 0.0); per_row]);
    }
}

#[test]
fn create_without_addmodel_adds_only_corrected() {
    let dir = temp_dir("clearcal_no_addmodel");
    let path = dir.join("t.ms");
    make_ms(&path, &sample_data());

    let rep = clearcal(&path, false, "", "").expect("clearcal");
    assert_eq!(rep.added, vec!["CORRECTED_DATA"]);
    let t = Table::open(&path, false).expect("open");
    assert!(t.colnames().iter().any(|n| n == "CORRECTED_DATA"));
    assert!(!t.colnames().iter().any(|n| n == "MODEL_DATA"));
}

#[test]
fn reset_respects_field_and_intent_selection() {
    let dir = temp_dir("clearcal_reset_sel");
    let path = dir.join("t.ms");
    let data = sample_data();
    make_ms(&path, &sample_data());
    clearcal(&path, true, "", "").expect("create");

    // Garbage in both scratch columns.
    {
        let (_r, mut t) = WritableTable::open_for_update(&path).expect("open");
        for name in ["CORRECTED_DATA", "MODEL_DATA"] {
            let idx = t
                .desc()
                .columns
                .iter()
                .position(|c| c.name == name)
                .expect(name);
            for r in 0..NROW {
                t.putcell(
                    idx,
                    r,
                    RecordValue::Array(ArrayValue {
                        shape: vec![NCHAN, NCORR],
                        data: ArrayData::Complex(vec![
                            (42.0, 42.0);
                            NCHAN as usize * NCORR as usize
                        ]),
                    }),
                )
                .expect("putcell");
            }
        }
        t.flush().expect("flush");
    }

    // field=1 (srcB) resets rows 3..6 only.
    let rep = clearcal(&path, false, "1", "").expect("reset");
    assert!(rep.added.is_empty());
    assert_eq!(rep.initialized_rows, 3);
    let corr = complex_cells(&read_col(&path, "CORRECTED_DATA"));
    let per_row = NCHAN as usize * NCORR as usize;
    assert_eq!(corr[3], data[3 * per_row..4 * per_row]);
    assert_eq!(corr[0], vec![(42.0, 42.0); per_row]);

    // intent=*BANDPASS* (STATE_ID 1 at rows 2, 3, 5 per the fixture).
    let rep = clearcal(&path, false, "", "*BANDPASS*").expect("reset intent");
    assert_eq!(rep.initialized_rows, 3);
    let corr = complex_cells(&read_col(&path, "CORRECTED_DATA"));
    for r in [2usize, 3, 5] {
        assert_eq!(corr[r], data[r * per_row..(r + 1) * per_row]);
    }
    assert_eq!(corr[0], vec![(42.0, 42.0); per_row]);
}

#[test]
fn create_ignores_selection() {
    let dir = temp_dir("clearcal_ignore_sel");
    let path = dir.join("t.ms");
    let data = sample_data();
    make_ms(&path, &sample_data());

    let rep = clearcal(&path, true, "srcB", "*NO_MATCH*").expect("clearcal");
    assert!(rep.selection_ignored);
    assert_eq!(rep.initialized_rows, NROW);
    let corr = complex_cells(&read_col(&path, "CORRECTED_DATA"));
    let per_row = NCHAN as usize * NCORR as usize;
    for r in 0..NROW as usize {
        assert_eq!(corr[r], data[r * per_row..(r + 1) * per_row]);
    }
}

#[test]
fn otf_model_keywords_follow_casa_rules() {
    let dir = temp_dir("clearcal_otf");
    let path = dir.join("t.ms");
    make_ms(&path, &sample_data());

    // Create path with addmodel: keywords cleared (addScrCols(addModel)).
    {
        let (_r, mut t) = WritableTable::open_for_update(&path).expect("open");
        t.putkeyword(
            "definedmodel_field_0",
            RecordValue::String("MODEL_KEY0".into()),
        );
        t.putkeyword("MODEL_KEY0", RecordValue::Int(3));
        t.putkeyword("KEEP_ME", RecordValue::Int(7));
        t.flush().expect("flush");
    }
    let rep = clearcal(&path, true, "", "").expect("clearcal");
    assert_eq!(
        rep.cleared_model_keywords,
        vec!["definedmodel_field_0", "MODEL_KEY0"]
    );
    {
        let t = Table::open(&path, false).expect("open");
        let kw = t.getkeywords();
        assert!(kw.contains("KEEP_ME"));
        assert!(!kw.contains("definedmodel_field_0"));
        assert!(!kw.contains("MODEL_KEY0"));
    }

    // Reset path (initcalset(1)) clears them too.
    {
        let (_r, mut t) = WritableTable::open_for_update(&path).expect("open");
        t.putkeyword(
            "definedmodel_field_1",
            RecordValue::String("MODEL_KEY1".into()),
        );
        t.putkeyword("MODEL_KEY1", RecordValue::Int(3));
        t.flush().expect("flush");
    }
    let rep = clearcal(&path, false, "", "").expect("reset");
    assert_eq!(rep.cleared_model_keywords.len(), 2);

    // `clear_model_keywords_only` is the delmod(otf=True) keyword half.
    {
        let (_r, mut t) = WritableTable::open_for_update(&path).expect("open");
        t.putkeyword(
            "definedmodel_field_2",
            RecordValue::String("MODEL_KEY2".into()),
        );
        t.putkeyword("MODEL_KEY2", RecordValue::Int(3));
        t.flush().expect("flush");
    }
    let removed = clear_model_keywords_only(&path).expect("clear keywords");
    assert_eq!(removed.len(), 2);
}

#[test]
fn errors_on_missing_data_and_bad_selection() {
    let dir = temp_dir("clearcal_errors");
    let bare = dir.join("bare.ms");
    ms::default_ms(&bare, None, None).expect("default_ms");
    assert!(clearcal(&bare, true, "", "").is_err());

    let path = dir.join("t.ms");
    make_ms(&path, &sample_data());
    // On the create path the selection is ignored, and with it unvalidated
    // (CASA: "We ignore selection if creating the scratch columns").
    clearcal(&path, true, "nosuchfield", "").expect("create ignores selection");
    // On the reset path a bad selection is an error, as CASA's selectvis.
    assert!(clearcal(&path, false, "nosuchfield", "").is_err());
    assert!(clearcal(&path, false, "99", "").is_err());
    assert!(clearcal(Path::new("/nonexistent/table"), true, "", "").is_err());
}

#[test]
fn reset_is_idempotent() {
    let dir = temp_dir("clearcal_idempotent");
    let path = dir.join("t.ms");
    let data = sample_data();
    make_ms(&path, &sample_data());
    clearcal(&path, true, "", "").expect("first");
    clearcal(&path, true, "", "").expect("second");
    let corr = complex_cells(&read_col(&path, "CORRECTED_DATA"));
    let model = complex_cells(&read_col(&path, "MODEL_DATA"));
    let per_row = NCHAN as usize * NCORR as usize;
    for r in 0..NROW as usize {
        assert_eq!(corr[r], data[r * per_row..(r + 1) * per_row]);
        assert_eq!(model[r], vec![(1.0, 0.0); per_row]);
    }
}
