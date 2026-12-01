//! `clearcal` — CASA's `casatasks.clearcal(vis, field, spw, intent, addmodel)`
//! as an in-place streaming pass.
//!
//! Semantics are pinned to the CASA sources, verified line by line:
//!
//! * `casatasks/private/task_clearcal.py`: `doinit` is true when
//!   `CORRECTED_DATA` already exists.  `cb.open(vis, addmodel=addmodel)` adds
//!   and initialises whatever scratch columns are missing **over the whole
//!   dataset** ("We ignore selection if creating the scratch columns").
//!   Only when `doinit` does the task then `cb.selectvis(field, spw, intent)`
//!   and `cb.initcalset(1)`, resetting the selected rows alone
//!   (`https://casadocs.readthedocs.io/en/v6.2.0/_modules/casatasks/calibration/clearcal.html`).
//! * `VisSetUtil::addScrCols` (`casatools/src/code/msvis/MSVis/VisSetUtil.cc`):
//!   the scratch columns are clones of `DATA`'s descriptor via
//!   `TableCopy::cloneColumnTyped<Complex>` into groups `TiledModel` /
//!   `TiledCorrected`; `CORRECTED_DATA` gets `DATA`'s column keywords.
//!   `remOTFModel` (the on-the-fly model keywords) runs only when
//!   `MODEL_DATA` is actually created.  `initScrCols(ms, addModel, addCorr)`
//!   initialises "only what we added".
//! * `VisSetUtil::initScrCols`: `CORRECTED_DATA` is filled from `DATA`;
//!   `MODEL_DATA` is `data.set(1.0)` with the cross-hands
//!   (`Stokes::RL, LR, XY, YX` = CORR_TYPE 6, 7, 10, 11) zeroed — unity in
//!   total intensity, zero in polarization, for every other CORR_TYPE
//!   (parallel hands *and* Stokes parameters) as CASA writes it.
//! * `initcalset(1)` additionally calls `VisModelDataI::clearModelI`
//!   (`VisSetUtil::remOTFModel`): the on-the-fly model records live in the
//!   main-table (or SOURCE-table) keyword set under `definedmodel_field_<id>`
//!   pointers to model keys (`VisModelData.h`: "Look for the keyword
//!   `definedmodel_field_x` in the Source table keywords (or the main table
//!   if source is not present).  This will point to another key which is
//!   going to point to the model."); the pointers and the keys they name are
//!   removed (`delmod`'s "on-the-fly model data keywords").
//!
//! `spw` is not implemented: the selection column of casatasks' clearcal is
//! single-range per spw only, and skarabina's MS contract is single-SPW.
//!
//! The data movement is one streaming pass: row chunks of `DATA` are read
//! once and written to `CORRECTED_DATA`, with `MODEL_DATA` filled from the
//! per-correlation unity template built from `POLARIZATION.CORR_TYPE`
//! (`DATA_DESCRIPTION.POLARIZATION_ID` selects the row).  Each chunk is
//! flushed before the next is read, so peak memory tracks the chunk, not the
//! table.  CASA's implementation writes the created `MODEL_DATA` twice
//! (`fillColumnData` with zeroes "results in two writes of the scratch
//! column where one would do"); this one writes every cell once.
//!
//! No HISTORY row is appended (skarabina writes no HISTORY anywhere).

use std::collections::HashMap;
use std::path::Path;

use crate::lockfile::LockOptions;
use crate::msutil::{clone_col, parse_coldesc, MsUtilError};
use crate::record::{ArrayData, ArrayValue, DataType, RecordValue, TableRecord};
use crate::tabledesc::ColumnDesc;
use crate::{Table, WritableTable};

/// What `clearcal` did to the MS.
#[derive(Debug, Clone, Default)]
pub struct ClearCalReport {
    /// Columns created (subset of `["MODEL_DATA", "CORRECTED_DATA"]`).
    pub added: Vec<String>,
    /// Rows initialised (the union over the columns written).
    pub initialized_rows: u64,
    /// True when a `field`/`intent` selection was given but the scratch
    /// columns were being created, so CASA parity ignored it.
    pub selection_ignored: bool,
    /// On-the-fly model keyword names removed from the MS (CASA's
    /// `initcalset(1)` / `remOTFModel` side effect).
    pub cleared_model_keywords: Vec<String>,
}

/// The rows a column is written over: everything, or an ascending list of
/// row numbers.
#[derive(Debug, Clone)]
enum Rows {
    All,
    List(Vec<u64>),
}

impl Rows {
    /// The contiguous `(start, len)` spans of these rows inside
    /// `[start, start+len)`.
    fn spans_in(&self, start: u64, len: u64) -> Vec<(u64, usize)> {
        let end = start + len;
        match self {
            Rows::All => vec![(start, len as usize)],
            Rows::List(rows) => {
                let lo = rows.partition_point(|&r| r < start);
                let hi = rows.partition_point(|&r| r < end);
                let mut out: Vec<(u64, usize)> = Vec::new();
                for &r in &rows[lo..hi] {
                    match out.last_mut() {
                        Some((s, n)) if *s + *n as u64 == r => *n += 1,
                        _ => out.push((r, 1)),
                    }
                }
                out
            }
        }
    }

    /// How many rows this covers in total.
    fn count(&self, nrow: u64) -> u64 {
        match self {
            Rows::All => nrow,
            Rows::List(rows) => rows.len() as u64,
        }
    }

    /// The union of two row sets.
    fn union(self, other: Rows) -> Rows {
        match (self, other) {
            (Rows::All, _) | (_, Rows::All) => Rows::All,
            (Rows::List(a), Rows::List(b)) => {
                let mut out = Vec::with_capacity(a.len() + b.len());
                let (mut i, mut j) = (0usize, 0usize);
                while i < a.len() || j < b.len() {
                    let v = match (a.get(i), b.get(j)) {
                        (Some(&x), Some(&y)) if x <= y => {
                            i += 1;
                            if x == y {
                                j += 1;
                            }
                            x
                        }
                        (Some(&x), Some(_)) | (Some(&x), None) => {
                            i += 1;
                            x
                        }
                        (None, Some(&y)) => {
                            j += 1;
                            y
                        }
                        (None, None) => unreachable!(),
                    };
                    if out.last() != Some(&v) {
                        out.push(v);
                    }
                }
                Rows::List(out)
            }
        }
    }
}

/// Rows visited as `(start, len)` chunks of at most `chunk_rows`, in
/// ascending order (the row set's contiguous runs, split to chunks).
fn chunk_runs(rows: &Rows, nrow: u64, chunk_rows: u64) -> Vec<(u64, u64)> {
    let mut out = Vec::new();
    match rows {
        Rows::All => {
            let mut s = 0;
            while s < nrow {
                let n = chunk_rows.min(nrow - s);
                out.push((s, n));
                s += n;
            }
        }
        Rows::List(list) => {
            let mut i = 0;
            while i < list.len() {
                let start = list[i];
                let mut n = 1u64;
                while i + (n as usize) < list.len()
                    && list[i + n as usize] == start + n
                    && n < chunk_rows
                {
                    n += 1;
                }
                out.push((start, n));
                i += n as usize;
            }
        }
    }
    out
}

/// Case-insensitive glob match with `*` and `?` (CASA intent patterns are
/// matched case-insensitively against `STATE.OBS_MODE`).
fn glob_match(pattern: &str, text: &str) -> bool {
    let p: Vec<char> = pattern.chars().flat_map(char::to_lowercase).collect();
    let t: Vec<char> = text.chars().flat_map(char::to_lowercase).collect();
    let (mut pi, mut ti) = (0usize, 0usize);
    let (mut star, mut mark) = (usize::MAX, usize::MAX);
    while ti < t.len() {
        if pi < p.len() && (p[pi] == '?' || p[pi] == t[ti]) {
            pi += 1;
            ti += 1;
        } else if pi < p.len() && p[pi] == '*' {
            star = pi;
            mark = ti;
            pi += 1;
        } else if star != usize::MAX {
            pi = star + 1;
            mark += 1;
            ti = mark;
        } else {
            return false;
        }
    }
    while pi < p.len() && p[pi] == '*' {
        pi += 1;
    }
    pi == p.len()
}

fn as_i64(v: &RecordValue) -> Option<i64> {
    match v {
        RecordValue::Int(i) => Some(*i as i64),
        RecordValue::Int64(i) => Some(*i),
        RecordValue::UInt(i) => Some(*i as i64),
        _ => None,
    }
}

/// Read one integer column of `t` as `i64`s.
fn int_column(t: &Table, name: &str) -> Result<Vec<i64>, MsUtilError> {
    let idx = t
        .colnames()
        .iter()
        .position(|n| n == name)
        .ok_or_else(|| MsUtilError::Storage(format!("column {name} does not exist")))?;
    let n = t.nrows();
    t.getcol(idx, 0, n)
        .map_err(|e| MsUtilError::Storage(format!("reading {name}: {e}")))?
        .iter()
        .map(|v| as_i64(v).ok_or_else(|| MsUtilError::Storage(format!("{name} is not integer"))))
        .collect()
}

/// Read one string column of `t`.
fn string_column(t: &Table, name: &str) -> Result<Vec<String>, MsUtilError> {
    let idx = t
        .colnames()
        .iter()
        .position(|n| n == name)
        .ok_or_else(|| MsUtilError::Storage(format!("column {name} does not exist")))?;
    let n = t.nrows();
    t.getcol(idx, 0, n)
        .map_err(|e| MsUtilError::Storage(format!("reading {name}: {e}")))?
        .iter()
        .map(|v| match v {
            RecordValue::String(s) => Ok(s.clone()),
            _ => Err(MsUtilError::Storage(format!("{name} is not a string"))),
        })
        .collect()
}

/// Read an array-of-int column (e.g. `POLARIZATION.CORR_TYPE`) row by row.
fn int_array_column(t: &Table, name: &str) -> Result<Vec<Vec<i64>>, MsUtilError> {
    let idx = t
        .colnames()
        .iter()
        .position(|n| n == name)
        .ok_or_else(|| MsUtilError::Storage(format!("column {name} does not exist")))?;
    t.getcol(idx, 0, t.nrows())
        .map_err(|e| MsUtilError::Storage(format!("reading {name}: {e}")))?
        .iter()
        .map(|v| match v {
            RecordValue::Array(a) => match &a.data {
                ArrayData::Int(xs) => Ok(xs.iter().map(|&x| x as i64).collect()),
                ArrayData::Int64(xs) => Ok(xs.clone()),
                _ => Err(MsUtilError::Storage(format!("{name} is not an int array"))),
            },
            _ => Err(MsUtilError::Storage(format!("{name} is not an array"))),
        })
        .collect()
}

/// `field` selection to FIELD_IDs: comma-separated FIELD_IDs or exact
/// FIELD.NAME matches (the skarabina subset of CASA's field syntax).  An
/// unknown name or out-of-range id is an error, as CASA's selection is.
fn resolve_field_ids(dir: &Path, spec: &str) -> Result<Vec<i32>, MsUtilError> {
    let mut ids: Vec<i32> = Vec::new();
    let fld_dir = dir.join("FIELD");
    if !fld_dir.join("table.dat").exists() {
        // Numeric ids still resolve against the main table.
        for tok in spec.split(',').map(str::trim).filter(|s| !s.is_empty()) {
            match tok.parse::<i64>() {
                Ok(id) if id >= 0 => ids.push(id as i32),
                _ => {
                    return Err(MsUtilError::Selection(format!(
                        "field {tok:?} cannot be resolved without a FIELD table"
                    )))
                }
            }
        }
        return Ok(ids);
    }
    let t = Table::open(&fld_dir, false).map_err(|e| MsUtilError::Storage(e.to_string()))?;
    let nfield = t.nrows();
    let names = string_column(&t, "NAME")?;
    for tok in spec.split(',').map(str::trim).filter(|s| !s.is_empty()) {
        match tok.parse::<i64>() {
            Ok(id) => {
                if id < 0 || id >= nfield as i64 {
                    return Err(MsUtilError::Selection(format!(
                        "field id {id} out of range (0..{nfield})"
                    )));
                }
                ids.push(id as i32);
            }
            Err(_) => {
                let matched: Vec<i32> = names
                    .iter()
                    .enumerate()
                    .filter(|(_, n)| n.as_str() == tok)
                    .map(|(i, _)| i as i32)
                    .collect();
                if matched.is_empty() {
                    return Err(MsUtilError::Selection(format!(
                        "field {tok:?} not found in the FIELD table"
                    )));
                }
                ids.extend(matched);
            }
        }
    }
    ids.sort_unstable();
    ids.dedup();
    Ok(ids)
}

/// The rows matching `field` and `intent` (an empty spec matches all rows).
/// `intent` is a comma-separated list of case-insensitive `*`/`?` patterns
/// matched against `STATE.OBS_MODE` (`STATE_ID` selects the row), the
/// skarabina subset of CASA's intent syntax.
fn select_rows(
    dir: &Path,
    read: &Table,
    field: &str,
    intent: &str,
) -> Result<Vec<u64>, MsUtilError> {
    let nrow = read.nrows();
    let mut mask = vec![true; nrow as usize];
    if !field.is_empty() {
        let ids = resolve_field_ids(dir, field)?;
        let fids = int_column(read, "FIELD_ID")?;
        for (r, m) in mask.iter_mut().enumerate() {
            *m = fids
                .get(r)
                .is_some_and(|f| ids.iter().any(|&i| i as i64 == *f));
        }
    }
    if !intent.is_empty() {
        let pats: Vec<String> = intent
            .split(',')
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_string)
            .collect();
        let mut obs_modes: Vec<String> = Vec::new();
        let state_dir = dir.join("STATE");
        if state_dir.join("table.dat").exists() {
            let t =
                Table::open(&state_dir, false).map_err(|e| MsUtilError::Storage(e.to_string()))?;
            obs_modes = string_column(&t, "OBS_MODE")?;
        }
        let sids = if read.colnames().iter().any(|n| n == "STATE_ID") {
            int_column(read, "STATE_ID")?
        } else {
            Vec::new()
        };
        let has_state_id = !sids.is_empty();
        for (r, m) in mask.iter_mut().enumerate() {
            *m = *m
                && has_state_id
                && sids.get(r).is_some_and(|&s| {
                    s >= 0
                        && usize::try_from(s)
                            .ok()
                            .and_then(|i| obs_modes.get(i))
                            .is_some_and(|obsm| pats.iter().any(|p| glob_match(p, obsm)))
                });
        }
    }
    Ok(mask
        .iter()
        .enumerate()
        .filter(|(_, m)| **m)
        .map(|(r, _)| r as u64)
        .collect())
}

/// The on-the-fly model keyword names in one keyword set: the
/// `definedmodel_field_<id>` pointers and the model keys they name
/// (`VisModelData.h`'s storage description).
fn model_keyword_names(rec: &TableRecord) -> Vec<String> {
    let mut rm: Vec<String> = Vec::new();
    for (i, f) in rec.desc.fields.iter().enumerate() {
        if f.name.starts_with("definedmodel_field_") {
            rm.push(f.name.clone());
            if let Some(RecordValue::String(k)) = rec.values.get(i) {
                if k != &f.name && rec.desc.field(k).is_some() {
                    rm.push(k.clone());
                }
            }
        }
    }
    rm
}

/// `VisSetUtil::remOTFModel` at the keyword level: remove the on-the-fly
/// model keywords from the main table and the SOURCE subtable.  Returns the
/// names removed.
fn clear_model_keywords(wt: &mut WritableTable, dir: &Path) -> Result<Vec<String>, MsUtilError> {
    let mut removed = model_keyword_names(&wt.desc().keywords);
    for name in &removed {
        wt.removekeyword(name);
    }
    let src_dir = dir.join("SOURCE");
    if src_dir.join("table.dat").exists() {
        let (_r, mut src) =
            WritableTable::open_for_update_with_lock(&src_dir, LockOptions::locking_default())
                .map_err(|e| MsUtilError::Storage(e.to_string()))?;
        let src_removed = model_keyword_names(&src.desc().keywords);
        if !src_removed.is_empty() {
            for name in &src_removed {
                src.removekeyword(name);
            }
            src.flush()
                .map_err(|e| MsUtilError::Storage(e.to_string()))?;
            removed.extend(src_removed);
        }
    }
    Ok(removed)
}

/// The `MODEL_DATA` unity cell for one DATA cell's shape: `(1, 0)` in every
/// correlation but the cross-hands (CORR_TYPE 6/7/10/11: RL, LR, XY, YX),
/// which are `(0, 0)` (`VisSetUtil::initScrCols`).
fn model_cell(av: &ArrayValue, zero: &[bool]) -> Result<RecordValue, MsUtilError> {
    let ncorr = *av.shape.last().unwrap_or(&1) as usize;
    let n = match &av.data {
        ArrayData::Complex(v) => v.len(),
        ArrayData::DComplex(v) => v.len(),
        _ => {
            return Err(MsUtilError::Storage(
                "clearcal needs a complex DATA column".into(),
            ))
        }
    };
    let unity = |i: usize| -> f64 {
        if zero.get(i % ncorr).copied().unwrap_or(false) {
            0.0
        } else {
            1.0
        }
    };
    let data = match &av.data {
        ArrayData::Complex(_) => {
            ArrayData::Complex((0..n).map(|i| (unity(i) as f32, 0.0f32)).collect())
        }
        _ => ArrayData::DComplex((0..n).map(|i| (unity(i), 0.0f64)).collect()),
    };
    Ok(RecordValue::Array(ArrayValue {
        shape: av.shape.clone(),
        data,
    }))
}

/// The cross-hand mask per correlation from `POLARIZATION.CORR_TYPE`, for
/// `DATA_DESCRIPTION` row `ddid` (via its `POLARIZATION_ID`).  Missing
/// subtables or rows degrade to "no cross-hands" (all unity).
fn cross_hand_mask(dir: &Path, ddid: i64) -> Vec<bool> {
    let dd_dir = dir.join("DATA_DESCRIPTION");
    let pol_dir = dir.join("POLARIZATION");
    if !(dd_dir.join("table.dat").exists() && pol_dir.join("table.dat").exists()) {
        return Vec::new();
    }
    let (Ok(dd), Ok(pol)) = (Table::open(&dd_dir, false), Table::open(&pol_dir, false)) else {
        return Vec::new();
    };
    let Ok(pol_ids) = int_column(&dd, "POLARIZATION_ID") else {
        return Vec::new();
    };
    let Some(&pid) = pol_ids.get(ddid as usize).filter(|&&p| p >= 0) else {
        return Vec::new();
    };
    let Ok(types_by_row) = int_array_column(&pol, "CORR_TYPE") else {
        return Vec::new();
    };
    let Some(types) = types_by_row.get(pid as usize) else {
        return Vec::new();
    };
    types
        .iter()
        .map(|&t| matches!(t, 6 | 7 | 10 | 11))
        .collect()
}

/// The row chunk for `chunk_rows` sizing: one chunk targets ~64 MiB of
/// complex samples on either side of the copy.
fn chunk_size(data_cd: &ColumnDesc) -> u64 {
    let bytes_per_row = match (&data_cd.data_type, &data_cd.shape) {
        (DataType::Complex, Some(s)) if !s.is_empty() => {
            s.iter().map(|&d| d.max(0) as u64).product::<u64>() * 8
        }
        (DataType::DComplex, Some(s)) if !s.is_empty() => {
            s.iter().map(|&d| d.max(0) as u64).product::<u64>() * 16
        }
        _ => 64 * 1024,
    };
    (64 * 1024 * 1024 / bytes_per_row.max(1)).clamp(256, 50_000)
}

/// `casatasks.clearcal(vis, field=..., intent=..., addmodel=...)` on `path`.
///
/// CASA parity:
///
/// * `CORRECTED_DATA` missing: the scratch columns are created (`MODEL_DATA`
///   only when `addmodel`) and initialised over the whole dataset; `field`
///   and `intent` are **ignored** (`selection_ignored` in the report).
/// * `CORRECTED_DATA` present: `CORRECTED_DATA` is reset to `DATA` and
///   `MODEL_DATA` (if present) to unity on the selected rows only.  With
///   `addmodel`, a missing `MODEL_DATA` is additionally created and filled
///   over the whole dataset.
/// * The on-the-fly model keywords are removed when the columns are reset
///   (`initcalset(1)`) or `MODEL_DATA` is created (CASA's `addScrCols`).
pub fn clearcal(
    path: &Path,
    addmodel: bool,
    field: &str,
    intent: &str,
) -> Result<ClearCalReport, MsUtilError> {
    let dir = crate::table::absolute_dir(path);
    if !dir.join("table.dat").exists() {
        return Err(MsUtilError::NotATable(dir.display().to_string()));
    }
    let (read, mut wt) =
        WritableTable::open_for_update_with_lock(&dir, LockOptions::locking_default())
            .map_err(|e| MsUtilError::Storage(e.to_string()))?;

    let names = read.colnames();
    let data_idx = names
        .iter()
        .position(|n| n == "DATA")
        .ok_or(MsUtilError::NoDataColumn)?;
    let data_desc = read
        .getcoldesc(data_idx)
        .ok_or_else(|| MsUtilError::Storage("DATA descriptor unreadable".into()))?;
    let data_cd = parse_coldesc(&data_desc)?;

    let nrow = read.nrows();
    let doinit = names.iter().any(|n| n == "CORRECTED_DATA");
    let corr_add = !doinit;
    let model_pre = names.iter().any(|n| n == "MODEL_DATA");
    let model_add = addmodel && !model_pre;
    let selection_given = !field.is_empty() || !intent.is_empty();

    // The reset selection (CASA ignores it when the columns are created).
    let sel: Vec<u64> = if doinit && selection_given {
        select_rows(&dir, &read, field, intent)?
    } else {
        (0..nrow).collect()
    };

    // Per-column write rows (see the semantics list above).
    let corr_rows = if corr_add {
        Rows::All
    } else {
        Rows::List(sel.clone())
    };
    let model_rows = if model_add {
        Rows::All
    } else if model_pre && doinit {
        Rows::List(sel)
    } else {
        Rows::List(Vec::new())
    };

    // Create the missing scratch columns: clones of DATA's descriptor
    // (`TableCopy::cloneColumnTyped`), `TiledShapeStMan` when DATA is not
    // tiled, carrying DATA's column keywords as CASA's clones do.
    let mut added: Vec<String> = Vec::new();
    for (name, comment, missing) in [
        ("CORRECTED_DATA", "The corrected data column", corr_add),
        ("MODEL_DATA", "The model data column", model_add),
    ] {
        if !missing {
            continue;
        }
        let group = match name {
            "MODEL_DATA" => "TiledModel",
            _ => "TiledCorrected",
        };
        // `TableCopy::cloneColumnTyped` clones DATA's data manager too (the
        // scratch columns CASA leaves behind keep DATA's storage layout) --
        // a clone of a StandardStMan DATA stays StandardStMan, which also
        // keeps a variable-shape DATA's per-row cells workable.
        let mut c = clone_col(&data_cd, name, comment, group);
        c.keywords = data_cd.keywords.clone();
        wt.addcol(c);
        added.push(name.to_string());
    }

    let idx_of = |name: &str| -> usize {
        wt.desc()
            .columns
            .iter()
            .position(|c| c.name == name)
            .expect("scratch column")
    };
    let corr_target = if corr_add || doinit {
        Some((idx_of("CORRECTED_DATA"), corr_rows))
    } else {
        None
    };
    let model_target = if model_add || (model_pre && doinit) {
        Some((idx_of("MODEL_DATA"), model_rows))
    } else {
        None
    };

    // One streaming pass over the union of the written rows.
    let union = match (&corr_target, &model_target) {
        (Some((_, a)), Some((_, b))) => a.clone().union(b.clone()),
        (Some((_, a)), None) => a.clone(),
        (None, Some((_, b))) => b.clone(),
        (None, None) => Rows::List(Vec::new()),
    };
    let mut initialized_rows = 0u64;
    if union.count(nrow) > 0 {
        // MODEL_DATA's per-correlation mask, per DATA_DESC_ID (cached).
        let ddids: Vec<i64> = if model_target.is_some() {
            int_column(&read, "DATA_DESC_ID").unwrap_or_else(|_| vec![0; nrow as usize])
        } else {
            Vec::new()
        };
        let mut mask_cache: HashMap<i64, Vec<bool>> = HashMap::new();
        let chunk_rows = chunk_size(&data_cd);
        for (start, len) in chunk_runs(&union, nrow, chunk_rows) {
            let cells = read
                .getcol(data_idx, start, len)
                .map_err(|e| MsUtilError::Storage(format!("reading DATA at row {start}: {e}")))?;
            if let Some((cidx, rows)) = &corr_target {
                for (s, n) in rows.spans_in(start, len) {
                    let off = (s - start) as usize;
                    wt.putcol(*cidx, s, &cells[off..off + n])
                        .map_err(|e| MsUtilError::Storage(e.to_string()))?;
                }
            }
            if let Some((midx, rows)) = &model_target {
                for (s, n) in rows.spans_in(start, len) {
                    let off = (s - start) as usize;
                    let mut vals = Vec::with_capacity(n);
                    for i in 0..n {
                        let row = s + i as u64;
                        let ddid = ddids.get(row as usize).copied().unwrap_or(0);
                        let zero = mask_cache
                            .entry(ddid)
                            .or_insert_with(|| cross_hand_mask(&dir, ddid));
                        match &cells[off + i] {
                            RecordValue::Array(av) => vals.push(model_cell(av, zero)?),
                            other => vals.push(other.clone()),
                        }
                    }
                    wt.putcol(*midx, s, &vals)
                        .map_err(|e| MsUtilError::Storage(e.to_string()))?;
                }
            }
            // Flush per chunk: the buffers are released and the chunk's
            // cells are on disk before the next read (bounded memory).
            wt.flush()
                .map_err(|e| MsUtilError::Storage(e.to_string()))?;
            initialized_rows += chunk_rows_written(&corr_target, &model_target, start, len);
        }
    }

    // `initcalset(1)` / `addScrCols(addModel)` clear the on-the-fly model
    // keywords; the create path only when MODEL_DATA is created.
    let cleared_model_keywords = if doinit || model_add {
        clear_model_keywords(&mut wt, &dir)?
    } else {
        Vec::new()
    };

    wt.flush()
        .map_err(|e| MsUtilError::Storage(e.to_string()))?;
    Ok(ClearCalReport {
        added,
        initialized_rows,
        selection_ignored: selection_given && !doinit,
        cleared_model_keywords,
    })
}

/// Distinct rows of the chunk covered by either write target (for the
/// report's `initialized_rows`).
fn chunk_rows_written(
    corr: &Option<(usize, Rows)>,
    model: &Option<(usize, Rows)>,
    start: u64,
    len: u64,
) -> u64 {
    let mut rows: Vec<u64> = Vec::new();
    for (_, r) in [corr, model].into_iter().flatten() {
        for (s, n) in r.spans_in(start, len) {
            rows.extend(s..s + n as u64);
        }
    }
    rows.sort_unstable();
    rows.dedup();
    rows.len() as u64
}

/// Remove only the on-the-fly model keywords (`delmod(otf=True)`'s keyword
/// half): the `definedmodel_field_<id>` pointers and the model keys they
/// name, in the main table and the SOURCE subtable.
pub fn clear_model_keywords_only(path: &Path) -> Result<Vec<String>, MsUtilError> {
    let dir = crate::table::absolute_dir(path);
    if !dir.join("table.dat").exists() {
        return Err(MsUtilError::NotATable(dir.display().to_string()));
    }
    let (_r, mut wt) =
        WritableTable::open_for_update_with_lock(&dir, LockOptions::locking_default())
            .map_err(|e| MsUtilError::Storage(e.to_string()))?;
    let removed = clear_model_keywords(&mut wt, &dir)?;
    if !removed.is_empty() {
        wt.flush()
            .map_err(|e| MsUtilError::Storage(e.to_string()))?;
    }
    Ok(removed)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn glob_match_cases() {
        assert!(glob_match("*BANDPASS*", "CALIBRATE_BANDPASS"));
        assert!(glob_match("*BANDPASS*", "calibrate_bandpass")); // case-insensitive
        assert!(glob_match("OBSERVE_TARGET", "OBSERVE_TARGET"));
        assert!(glob_match("OBSERVE_*", "OBSERVE_TARGET#ON_SOURCE"));
        assert!(glob_match("?A?B", "xAYB"));
        assert!(glob_match("*", ""));
        assert!(!glob_match("*BAND*", "OBSERVE_TARGET"));
        assert!(!glob_match("BANDPASS", "CALIBRATE_BANDPASS"));
        assert!(!glob_match("*a*b*", "xyz"));
        assert!(glob_match("*a*b*", "xaybz"));
    }

    #[test]
    fn rows_spans_and_chunking() {
        let rows = Rows::List(vec![1, 2, 3, 7, 9, 10]);
        assert_eq!(rows.spans_in(0, 5), vec![(1, 3)]);
        assert_eq!(rows.spans_in(2, 8), vec![(2, 2), (7, 1), (9, 1)]);
        assert_eq!(rows.count(100), 6);
        assert_eq!(Rows::All.count(42), 42);
        assert_eq!(chunk_runs(&Rows::All, 10, 4), vec![(0, 4), (4, 4), (8, 2)]);
        assert_eq!(chunk_runs(&rows, 100, 3), vec![(1, 3), (7, 1), (9, 2)]);
    }

    #[test]
    fn rows_union() {
        match Rows::List(vec![1, 3]).union(Rows::List(vec![3, 4])) {
            Rows::List(v) => assert_eq!(v, vec![1, 3, 4]),
            Rows::All => panic!("union of lists must stay a list"),
        }
        assert!(matches!(Rows::List(vec![1]).union(Rows::All), Rows::All));
    }

    #[test]
    fn model_cell_cross_hands() {
        // CORR_TYPE [9, 12] = XX, YY: unity in both.
        let av = ArrayValue {
            shape: vec![2, 2],
            data: ArrayData::Complex(vec![(0.0, 0.0); 4]),
        };
        let v = model_cell(&av, &[false, false]).unwrap();
        match v {
            RecordValue::Array(a) => match &a.data {
                ArrayData::Complex(xs) => {
                    assert_eq!(xs, &vec![(1.0, 0.0); 4])
                }
                _ => panic!("complex out"),
            },
            _ => panic!("array out"),
        }
        // CORR_TYPE [9, 10, 11, 12] = XX, XY, YX, YY: cross-hands zero.
        let av4 = ArrayValue {
            shape: vec![1, 4],
            data: ArrayData::Complex(vec![(0.0, 0.0); 4]),
        };
        let v4 = model_cell(&av4, &[false, true, true, false]).unwrap();
        match v4 {
            RecordValue::Array(a) => match &a.data {
                ArrayData::Complex(xs) => {
                    assert_eq!(xs, &vec![(1.0, 0.0), (0.0, 0.0), (0.0, 0.0), (1.0, 0.0)])
                }
                _ => panic!("complex out"),
            },
            _ => panic!("array out"),
        }
    }

    #[test]
    fn chunk_size_tracks_cell_size() {
        let mut cd = ColumnDesc {
            name: "DATA".into(),
            comment: String::new(),
            data_type: DataType::Complex,
            data_manager_type: "TiledColumnStMan".into(),
            data_manager_group: "DATA_GROUP".into(),
            options: 4,
            ndim: 2,
            shape: Some(vec![2, 2511]), // (ncorr, nchan) CASA order
            max_length: 0,
            keywords: Default::default(),
            kind: crate::tabledesc::ColumnKind::Array,
            tile_shape: None,
        };
        // 2 * 2511 * 8 B = ~40 KB per row -> ~1600 rows per 64 MiB chunk.
        assert_eq!(chunk_size(&cd), 1670);
        cd.shape = Some(vec![2, 128]);
        assert_eq!(chunk_size(&cd), 32768);
    }
}
