# Changelog

All notable changes to this project are documented here. Completed `TODO.md`
subtasks are moved here.

## [Unreleased]

## [3.8.47] - 2026-12-25

### Fixed

- **A damaged storage-manager header can no longer end the process with an
  unbounded allocation** (#50).  `tsm::parse_header`,
  `aipsio::Reader::read_iposition` and every other file-driven count
  (`tabledesc`'s `ncols`, `columnset`'s data-manager count and `Block`
  counts, `record`'s `RecordDesc` field count and `Array` element count,
  `ssm`'s index stream / index count / string-bucket lengths, `ism`'s index
  blocks and per-column row lists, `table.lock`'s sync counters) reserved a
  `Vec` for the count *before* checking it against the buffer length.  One
  wrong byte could ask for hundreds of GB; an allocator that refuses aborts
  the process, which `catch_unwind` cannot catch.  Counts now reserve at
  most what the buffer can still hold (`Reader::remaining` /
  `capacity_for`), so an out-of-range count decodes to the ordinary
  `Truncated` error; nine regression tests cover the damaged-header path
  (including a single-byte corruption sweep of a real TSM header).

## [3.8.46] - 2026-12-02

### Added

- **`clearcal`: CASA's `casatasks.clearcal(vis, field, spw, intent,
  addmodel)` as a streaming in-place pass** — `casacure.tables.clearcal(msname,
  addmodel=False, field='', intent='')` plus the Rust `casacure::clearcal`
  core and `casacure::clearcal::clear_model_keywords_only`.  The scratch
  columns are created as clones of `DATA`'s descriptor
  (`TableCopy::cloneColumnTyped` parity: same element type, same data
  manager, `TiledModel`/`TiledCorrected` groups, `DATA`'s column keywords)
  and initialised over the whole dataset with `field`/`intent` ignored,
  exactly as CASA ignores its selection on that path; with `CORRECTED_DATA`
  already present the reset honours `field` (comma-separated FIELD_IDs or
  exact FIELD.NAME values) and `intent` (comma-separated case-insensitive
  `*`/`?` patterns matched against `STATE.OBS_MODE`) as CASA's `selectvis`
  does.  `MODEL_DATA` is unity in total intensity and zero in the
  cross-hands (CORR_TYPE 6/7/10/11: RL, LR, XY, YX — `VisSetUtil::initScrCols`'s
  fill), and the on-the-fly model keywords (`definedmodel_field_<id>` and
  the keys they name, in the main table and SOURCE subtable) are removed
  where CASA's `initcalset(1)` / `addScrCols(addModel)` remove them.  The
  data movement is one streaming row-chunked pass (a chunk targets ~64 MiB
  and is flushed before the next is read), so peak memory tracks the chunk
  rather than the table; CASA writes a created `MODEL_DATA` twice and this
  writes every cell once.  The binding runs around the shared writable
  backing (pending writes flushed first, the backing re-materialised
  afterwards), so live handles see the result.

### Fixed

- **A table's writable backing no longer outlives its handles.**  The Python
  binding's write registry held a strong reference per table opened in the
  process, pinning every mapped file open for the rest of it -- a suite that
  opened a few hundred tables (or a run that visited many MSs) exhausted the
  descriptor limit at the common `ulimit -n 1024`.  The registry is weak
  now: while any handle is open the backing is still shared by them all, and
  the last close releases it and its files.
- **A tiled column added to a non-empty table can be filled in chunks**
  (`build_tsm_data`): the never-yet-written rows of a variable-shape column
  arrive as its default cell -- an empty array -- and were rejected by the
  tile writer's uniform-cell-size check ("unsupported tiled element type
  Complex" for a complex column), so `addcols` + a chunked `putcol` stream
  died on the first flush of any table above one chunk.  An empty cell is
  now written as a zero-filled cell of the column's shape, which is what
  the reader already assumes for unset tiled cells.
- **`clearcal` clones keep `DATA`'s data manager** (`TableCopy::cloneColumnTyped`
  clones the storage manager too).  The clone previously forced
  `TiledShapeStMan` whenever `DATA` was not tiled (the `addImagingColumns`
  convention), which a StandardStMan `DATA` with variable-shape cells cannot
  back at scale; a StandardStMan clone keeps the per-row layout.
- **`getcoldesc` keeps an unconstrained column's `ndim` of -1** instead of
  clamping it to 0 (which the Python binding's `getcoldesc` never did).  A
  clone of a variable-shape `DATA` (`clearcal`, the Rust
  `addImagingColumns`) came out looking like a scalar column, and dask-ms
  dropped it from the dataset with "Scalars in column ... are not currently
  handled" — so a scratch column created over a variable-shape MS never
  reached an `xds_to_table` write.

## [3.8.45] - 2026-11-16

### Fixed

- **IncrementalStMan array and string columns are read and written
  (issue #48).** The issue-#47 stop-gap raised a named error for these
  kinds; they now decode end to end, matching how casacore stores them: an
  array cell is an 8-byte reference into `table.f{seq}i` pointing at a
  standard `StIndArray` record (the same record format StandardStMan
  uses — fixed and variable shape alike, a null reference for a
  never-written row, so `iscelldefined` and the issue-#49 refusal work on
  ISM tables too), and a scalar string is an inline
  `[u32 cell_bytes = 4 + nchar][chars]` cell, interval-compressed like
  scalars. Writes cover the same kinds: create, `putcell`/`putcol` +
  `flush` (the in-place patch declines them and the flush rebuilds the
  file, emitting `table.f{seq}i`), `addrows` growth and `addcols` into an
  ISM group. Real python-casacore reads every casacure-written ISM table
  (round-trip tests hand the files to a subprocess). The one kind still
  refused is an *array of strings* (string-bucket content no fixture
  covers): the #47 named error stays. Fixtures `ism_arrays.tab` (all cell
  kinds, per-row shapes, strings up to 20 chars) and `ism_buckets.tab`
  (5000 rows across many buckets) are generated by
  `tests/make_fixtures.py`; unit tests round-trip the writer through the
  reader in both byte orders' layout; `DIFFERENCES.md` updated.

- **IncrementalStMan files reproduce the casacore C++ output's canonical
  layout (issue #48 follow-up).** Byte-level comparison against
  python-casacore-written tables (new `tests/test_ism_byte_parity.py`)
  drove the writer to casacore's format constants: header persistent-cache
  size 1 and unique number = one per indirect array column, the array index
  file at version 1 with a 4-byte reference count per `StIndArray` record,
  and buckets filled to exactly the capacity `ISMBucket::canAddData`
  accounts — single-column tables now come out byte-identical through every
  bucket. Bucket boundaries beyond the single-column case stay
  row-atomic rather than casacore's session-history-dependent mid-row
  splits (casacore's own putcol vs putcell outputs differ; see
  DIFFERENCES.md), with values identical either way.

- **Reading a never-written variable-shape column raises like casacore
  instead of returning a silent `(nrow, 0, ..., 0)` (issue #49).** The
  #45-era behavior stacked every undefined cell into a zero-sized guess,
  which broke dask-ms-2 (9 tests) and skarabina (114 tests) against
  3.8.44 — both held their locks at 3.8.41. `getcol`, `getcolnp`,
  `getcolslice`, `getcolslicenp`, `getcell`, `getcellslice` and
  `getcellslicenp` now refuse at the first undefined row of the read with
  casacore's own message (`SSMIndColumn::getShape` /
  `SSMIndStringColumn::getShape: no array in row N in column C of table T`),
  on read and write handles alike; `getvarcol` maps an undefined cell to
  `False`, as python-casacore's `isDefined` walk does. Scalar and
  fixed-shape columns are untouched (issue #8 defaults). One deliberate
  corner remains: casacore tolerates a read when the first row of the range
  holds an explicitly-written *empty* array (it short-circuits a
  zero-element column shape); casacure stores an empty putcell as the same
  null reference as a never-written row, so it cannot tell the two apart
  and raises. Regression tests in `tests/test_undefined_cells.py` and
  `tests/test_core_tables_e2e.py`; the #45-era pins
  (`test_getcol_stacks_defined_cells_past_an_undefined_one`,
  `test_undefined_string_array_cells_survive_rewrite`) are re-pointed at
  the oracle, which they had contradicted.

## [3.8.44] - 2026-11-14

## [3.8.43] - 2026-11-14

## [3.8.42] - 2026-11-14

### Fixed

- **IncrementalStMan array and string columns raise a named error instead of
  returning garbage (issue #47).** casacure reads ISM columns as one scalar
  per row; for a column casacore wrote as an ISM array (fixed or variable
  shape — e.g. `WEIGHT`/`SIGMA` in makems/timba-generated MSs) that decoded
  the ISM offsets as data, returning plausible-looking float32 garbage of
  shape `(nrow,)` with no error. `IsmFile::for_each_cell_raw` — the funnel
  for every ISM read — now refuses array columns loudly
  (`IncrementalStMan array column X is not supported yet`), alongside the
  existing string refusal, until array/string cells are decoded. The guard
  keys on `ColumnKind::Array` (the same discriminator the StandardStMan
  path uses): casacore stores scalar columns with `ndim=0` in `table.dat`,
  so an `ndim` check would misfire on the scalars that read correctly.
  Regression tests: a new casacore-written fixture `ism_arrays.tab` (the
  issue's reproducer column set) asserted from Rust
  (`compat_fixtures.rs::fixture_ism_arrays_raise`) and Python
  (`tests/test_ism_unsupported.py`); unit test in `ism.rs`; `DIFFERENCES.md`
  documents the named-error behaviour.

## [3.8.41] - 2026-11-10

### Fixed

- **Keyword records are written Variable, so casacore and CASA can modify a
  casacure-written table (issue #41).** Every record casacure made (the
  table, column and private keyword sets, nested keyword records, dicts from
  the bindings) carried record type 0, `RecordInterface::Fixed`; casacore
  makes all of them Variable (`TableRecord()`). On a Fixed set, casacore
  refuses to add a field (`Record cannot be changed (fixed structure)`), so
  real python-casacore could not `putkeyword` or `putcolkeyword` a new
  keyword, nor `addcols` a tiled column (it registers a hypercolumn in the
  private keyword set). CASA's `clearcal` adds `MODEL_DATA` by cloning
  DATA's storage manager, so it failed on every skarabina 1.0.22+ averaged
  MS, with a misleading `TableDesc::add; columns not disjoint` from its
  fallback, and left a half-added column behind. New records are now
  Variable (`RECORD_VARIABLE`; `TableRecord::default()` too); records read
  from disk keep their type.

- **A Variable nested record is written framed, as casacore does.** The
  writer put every nested record's description into its parent's, the
  layout casacore uses only for a Fixed sub-record (`TableRecordRep::
  addField`). casacore then read e.g. `MEASINFO` as a fixed layout, and
  adding a field to it (`MEASINFO.TabRefTypes`) wrote a table it could not
  reopen (`AipsIO::getend: part of object not read`). A Variable (or empty)
  sub-record is now described in its parent only as a record and written
  with its own description and type; a Fixed one read from disk keeps the
  bare layout.

- **TiledColumnStMan headers carry the tile shape.** The header's root
  IPosition is casacore's `tileShape_p`, reported as dminfo
  `SPEC.DEFAULTTILESHAPE` and used by CASA when it clones a column's storage
  manager; casacure wrote it empty. Regression tests:
  `tests/test_record_type.py` (real python-casacore adds keywords, nested
  fields and tiled columns to a casacure-written table, and casacure reads
  them back; a casacore table casacure added keywords to stays extendable)
  and Rust unit tests in `record.rs` and `tsm.rs`. Checked end to end: a
  skarabina 1.0.24 average written with this build passes CASA `clearcal`,
  `setjy`, `flagmanager` and `gaincal`.

## [3.8.40] - 2026-11-09

### Fixed

- **String-array keywords in a description are written as `Array<String>`
  again, so CASA can open the table (issue #40).** The JSON round-trip
  `table()` uses for a new description was asymmetric: `to_json_string`
  encodes an array as `{"shape":[…],"array":[…]}`, but the parser read any
  object back as a `Record`. `QuantumUnits: ['m','m','m']` and
  `FLAG_CATEGORY`'s `CATEGORY: []` therefore landed on disk as sub-records
  where casacore declares `Array<String>` — CASA refused the table
  (`TableRecordRep::get_pointer - incorrect data type used for field
  QuantumUnits`) and the description's fixed structure made it unrepairable
  afterwards (`removecolkeyword` → "Record cannot be changed"). The parser
  now inverts the exact two-field encoding (a genuine record that merely
  carries a `shape` and an `array` field alongside a third keeps its type),
  and the bindings turn any `{shape, array}` dict a caller passes back into
  an array, so re-writing a description read from an older table repairs it
  the way python-casacore does. Root cause of tmolteno/skarabina#14; hit by
  every dask-ms-2 `xds_to_table` write (skarabina's averaged MSs, tart2ms's
  output) — python-casacore reads the written tables back as arrays again.

- **`putcolkeyword` stores numpy string arrays as `Array<String>`, not their
  repr (issue #40).** `np.array(['s'])` (dtype `U`/`S`) has no rust-numpy
  element type and fell through to the `str()` fallback, writing the keyword
  as `"['s']"`; such arrays are now iterated into a string array (numpy
  *scalars* stay plain strings). Regression tests:
  `tests/test_keyword_arrays.py` (5 tests — description lists, numpy
  `putcolkeyword`, the empty list, dict-form repair, `addcols`), each read
  back through casacure **and**, where available, through real
  python-casacore — the CASA-side oracle.

## [3.8.39] - 2026-11-07

### Fixed

- **`unlock()` refreshes the schema guard's snapshot after its implicit
  flush.** casacore's `unlock()` physically flushes pending writes (so other
  processes see them once the lock drops), but the binding kept `disk_columns`
  at its last-sync value. The handle's *own* unlock-flush after `addcols`
  therefore read as a foreign schema change at the next `flush()`/`putcol`,
  and the write was refused with "the table's columns changed on disk …
  while this handle holds unflushed writes". dask-ms's add-column
  choreography — `lock(write=True)`, `addcols`, `unlock`, `putcol`,
  `flush` — hit it on every new column (10 dask-ms tests red on 3.8.38).
  The foreign-writer guard (issue #30) is untouched:
  `tests/test_cross_writer_visibility.py` still refuses genuine out-of-band
  schema changes (6/6), and a regression test pins the dask-ms sequence
  (`test_unlock_after_addcols_flushes_without_tripping_the_guard`).

- **`getcol` on a ragged `Array<String>` column stacks like python-casacore
  instead of raising.** Every row is cut (or padded) to the first row's
  shape and returned as the `{"array", "shape"}` dict, exactly as
  python-casacore 3.8.1 does — byte-identical on a real MS
  `HISTORY.CLI_COMMAND` (`[nrow, 1]`, each row's first element). The issue
  #25 refusal stays for numeric variable-shape columns, which casacore also
  raises on (`StManIndArray::get shapes not conforming`). On 3.8.38
  dask-ms's `dask-ms convert` failed on any MS with HISTORY entries
  (`getcol: cells of shape … cannot be stacked`).

## [3.8.38] - 2026-11-05

### Changed

- **One abi3 wheel per platform** (issue #39): the PyPI wheels are now
  built against CPython's stable ABI (`pyo3/abi3-py39`), tagged
  `cp39-abi3` — a single wheel per platform installs on every CPython
  from 3.9 upward, replacing the per-CPython-version matrix (and with it
  the per-version drift class that produced issue #35). macOS and
  Windows now cover 3.9 too. The publish workflow shrinks from twelve
  build jobs to six. Linux additionally ships the free-threaded
  `cp314-cp314t` wheel (built without the abi3 feature: with it on,
  maturin tags the 3.14t build cp39-abi3 — the feature is passed per
  build in `publish-python.yml`, never set in Cargo.toml, and
  `tests/test_publish_workflow.py` pins both halves). PyPy wheels are no
  longer built — PyPy does not implement the stable ABI; the sdist
  covers it. The NumPy C-API is resolved at runtime by rust-numpy, so
  the abi3 wheel runs on numpy 1.x and 2.x alike (verified on 3.10 with
  numpy 1.26 and 2.2).

### Added

- **`iscelldefined(columnname, rownr)`** (issue #32), python-casacore's
  `table.iscelldefined` — whether a cell holds a value. A scalar or
  fixed-shape-array cell is defined in every row (matching
  `ColumnDesc::isFixedShape`); a variable-shape array cell is defined
  only when the storage manager holds an array for the row
  (`isShapeDefined`: SSM probes the null/zero-length cell reference,
  TSM the tile presence). This is the only way a caller can tell an
  undefined cell from one holding its default value (#8's
  read-as-defaults convention keeps the read paths uniform). Pending
  buffered writes count as defined; a row added but never written reads
  as the schema default — "no array" for a variable-shape column.

- **`table` grows `getcellslicenp` and `putcellslice`** (issue #37) —
  python-casacore's per-cell slice methods, absent from casacure until now,
  so code ported from casacore died with
  `AttributeError: 'builtins.table' object has no attribute ...`.
  `getcellslicenp(column, buf, rownr, blc, trc, inc=[])` fills `buf` from one
  cell's slice and returns `None`; the buffer carries the *slice's* shape —
  no leading row axis, unlike `getcolslicenp` — must match it exactly
  (casacore's `ArrayColumn::getSlice` conformance) and be C-contiguous
  (`ValueError`, as `getcolslicenp` already raises).
  `putcellslice(column, rownr, value, blc, trc, inc=[])` writes `value` —
  exactly the slice's shape, no leading row axis and no broadcast (casacore
  refuses a scalar value with a conformance error) — into one cell, with
  `inc` as the per-dimension stride (strided writes reproduce casacore's
  readback element for element). Both share the machinery issue #36 built:
  `slice_arg` for the corners, the rank checks, and `putcolslice`'s
  stride overlay — `putcellslice` is that overlay pinned to one row with the
  value promoted to a leading 1-axis, the same trick `putcell` uses for
  `putcol` — and both refuse scalar columns (issue #38). Every expectation
  in the tests is pinned against python-casacore 3.8.1. Tests:
  `tests/test_cell_slice_methods.py` (11).

### Fixed

- **`getcol` of a variable-shape column whose rows differ in shape raises**
  (issue #25), as casacore does. It used to cut every row to the first row's
  shape without a message. Empty (undefined) cells stay exempt and read as
  defaults (issue #8).
- **The slice APIs take python-casacore's scalar `blc`/`trc`/`inc`;
  `getcellslice` grows `inc`, `putcolslice` grows `inc`/`rowincr` and
  refuses wrong-rank slices instead of panicking** (issue #36).  A bare int
  becomes a length-1 `IPosition` like casacore's — `int`, `bool`, numpy
  integers and 0-d integer arrays, all verified against python-casacore
  3.8.1 — selecting a whole 1-D cell, and failing *in the slicer*: a
  `RuntimeError` on any other rank, where casacure used to raise `TypeError`
  before slicing started, invisible to the callers that catch `RuntimeError`
  (casacore's idiom).  `float`/`str`/`None` keep raising `TypeError`, which
  matches casacore's `ArgumentError` (a `TypeError` subclass).  `getcellslice`
  had no `inc` parameter and `putcolslice` neither `inc` nor `rowincr`, so
  python-casacore's documented forms failed on arity alone; casacure's
  documented legacy positional form (an integer in the `inc` slot means
  `startrow`) keeps working through the shared `split_inc_startrow_nrow`, so
  `tests/test_subcell_tiles.py`'s `putcolslice(col, val, blc, trc, startrow,
  nrow)` is unaffected.  `putcolslice` now checks the corner/value ranks
  before its overlay loop — a wrong-rank slice used to panic across the FFI
  boundary (`PanicException: index out of bounds`) where casacore raises
  `Slicer error:Shape IPosition-lengths differ from ndim()` — and honours
  `inc` as the per-dimension stride of the write, reproducing casacore's
  strided result (`[[9, 2, 9, 4], ...]`) exactly.  Tests:
  `tests/test_slice_arguments.py` (10).
- **The slice APIs validate like casacore's: empty corners raise, scalar
  columns are refused, and buffer/value mismatches fail instead of filling
  or writing partially** (issue #38).  casacore's `Slicer` compares every
  corner `IPosition` against the cell's `ndim()`, so `blc=[]`/`trc=[]` is
  always a `RuntimeError` — casacure's core read the empty slice as "the
  whole cell", an internal idiom the `-1` corner conversion feeds (and
  dask-ms's `(-1, ..)` whole-cell idiom relies on) that now stays internal:
  only the Python-visible empty corners are refused, and the `-1` form still
  means begin/end in both libraries.  Every slice entry point now refuses a
  scalar column (`column S is not an array column`, RuntimeError) — casacore
  refuses one from all of them, where casacure sliced happily; plain
  `getcol`/`getcell` reads are untouched.  `getcolslicenp` checks its buffer
  against the exact slice shape — too big, too small and wrong-row buffers
  all raise casacore's `ArrayColumn::getColumn ... Table array conformance
  error` class of error on both the whole-cell fast path and the per-cell
  path, where casacure filled whatever overlapped (`fill_flat` is
  bounds-checked, so no memory was at risk — the caller just silently got
  partial data).  `putcolslice` refuses — before a single cell is written,
  so a refusal never leaves a half-written window — a value whose row count
  or per-dimension extent differs from what would be written, and a window
  past the last row (casacore's `putColumnCells`/`putSlice` conformance);
  its `nrow` default is now casacore's `-1`: the rest of the column, with
  the value required to cover exactly those rows (the old value-driven
  default silently wrote a prefix).  Each refusal names the casacore error
  it mirrors, and all six entry points share one validation path
  (`check_slice_request`, `put_slice_overlay`).  Tests:
  `tests/test_slice_validation.py` (8).

### Tests

- **The recent fixes gained the coverage they were missing.**
  Issue #33's container-naming refusal is now pinned hermetically:
  `crates/casacure/tests/multifile_open.rs` shapes a MultiFile directory by
  hand (real `table.dat`, no `table.f*`, one container) for both `table.mf`
  and `table.mfh5`, and bounds the check both ways — a plain missing data
  file still says `table.f0: No such file...`, an absent directory never
  says MultiFile — where the Python fixture test needs real python-casacore
  to create the table and covers `table.mf` only;
  `tests/test_getvarcol_and_multifile.py` grows the same hermetic check at
  the Python surface (a read-only open, since a same-process writable
  reopen attaches to the live backing by design).  Issue #25's stacking
  check is split into the pure `first_shape_conflict` — behaviour
  unchanged, it only lifts the decision out of the `PyErr` construction,
  whose symbols cannot link under pyo3's `extension-module` — with 6 unit
  tests over its decision table (undefined, zero-dim and scalar cells stay
  exempt per issue #8, and never mask a real difference), and
  `tests/test_core_tables_e2e.py` pins the check's second call site
  (`getcolslice`) plus `getcell` and the refusal message against
  python-casacore 3.8.1's behaviour: a slice every row satisfies stacks, a
  slice past the shortest row raises rather than clipping.  Issue #30's
  cross-writer staleness decision (`disk_columns_differ`) gains 4 unit
  tests — an added or removed out-of-band column counts as changed, the
  backing owner's own set does not, and an unreadable or corrupt
  `table.dat` counts as changed too (the corner
  `tests/test_cross_writer_visibility.py`'s six end-to-end scenarios do not
  produce).  Issue #35's silent matrix drift gets
  `tests/test_publish_workflow.py` (3 tests; PyYAML added to `.[dev]` and
  both CI installs): the macOS and Windows
  matrices must build exactly the CPython range the README table promises,
  both Linux architectures must be built through manylinux with the sdist
  exactly once, and the Linux range must equal `requires-python` —
  mutation-checked: dropping the macOS 3.10 entry fails the suite.

## [3.8.37] - 2026-11-03

### Fixed

- **Every table now gets a `table.info` on creation, and the Python `table`
  grows `info()` / `putinfo()` / `addreadmeline()`** (issue #23).  casacore
  writes a `table.info` into every table directory it creates — a plain
  table `Type = \nSubType = \n\n`, a Measurement Set's main table
  `Type = Measurement Set` plus the MS readme — and consumers branch on it:
  python-casacore reading a casacure-written MS reported
  `{'type': '', …}` where casacore's own output says `Measurement Set`.
  The file is now written by `create_table` (the plain default; a rewrite
  of an existing table keeps the marker its creator wrote, like the
  in-place regeneration already kept it), `default_ms` sets the MS type
  and readme on the main table (the subtables stay plain), and the image
  path's writer shares the same serialiser (its bytes are unchanged).
  The file is byte-exact casacore — probed against python-casacore 3.8.1
  and the casacore-written golden fixtures (`PARENT.tab`, disko's
  `test.ms`): a table directory copied between backends diffs empty on
  `table.info`, and each backend reads what the other wrote.  `info()`
  reads the file (a missing file reads as empty strings, like casacore,
  and is not recreated by open/close); `putinfo(dict)` merges — fields
  absent from the dict keep their value, the readme is stored as whole
  lines (a missing trailing newline is appended), and unknown fields raise
  python-casacore's `Name of field X must be type, subType or readme`;
  `addreadmeline(line)` appends a readme line.  A read-only handle refuses
  `putinfo`/`addreadmeline` like every other write.  Tests:
  `crates/casacure/tests/table_info.rs`, `tests/test_table_info.py`
  (incl. real python-casacore round-trips in both directions).
- **The test-suite is hermetic: it never fetches IERS data over the
  network** (`tests/conftest.py`).  The century grid in
  `tests/test_measures.py` asks astropy for `AltAz` epochs beyond its
  bundled IERS predictive range, which triggers `iers.conf.auto_download`
  (`auto_max_age = 30` days): on a host where that fetch stalls — a
  read-only `~/.astropy/cache`, the primary URL answering 400 and the
  mirror streaming 3.7 MB in 23 s or never answering — the suite wedged in
  `ssl.read` at zero CPU with no timeout (observed: 35 minutes inside
  `test_azel_matches_astropy_over_a_century`, while the suite itself takes
  88 s).  `pytest_configure` now sets `auto_max_age = None` (→ `float.max`,
  which gates both `_refresh_table_as_needed` *and* the staleness error
  that would otherwise be raised in its place) and a 20 s socket timeout,
  so the reference stays the installed `astropy-iers-data` release — what
  MEASURES_ACCURACY.md documents the contract against.  Unchanged
  otherwise: 505 passed / 37 skipped / 3 xfailed, century grid worst
  0.026″ (the documented figure).

## [3.8.36] - 2026-11-02

### Fixed

- **`getdminfo()` reports the requested data-manager `NAME` for
  IncrementalStMan managers instead of the type name.** casacure persisted
  the name into `table.dat` (the `"ISM"` blob `ISMBase::flush` writes) but
  never parsed it back on read, so a manager requested as `IndexingGroup`
  came back as `IncrementalStMan`, diverging from python-casacore and
  breaking dask-ms's `test_ms_builder`. The name is now decoded from the
  `"ISM"` blob (version-agnostic, with the old type-name fallback for
  unknown managers), which also lets `addcols` uniquify new managers
  against real names rather than the type.
- **String-array columns whose content chains across string buckets read
  correctly** (`SSMStringHandler::putData` splits over-long payloads across
  buckets via `getNewBucket`, and `getData` reads them as a logical
  stream). `getcol` on `Array<String>` columns — e.g. an MS
  `HISTORY.CLI_COMMAND` — now follows `nextBucket` like the scalar path
  already did; previously any cell with `16 + offset + length` beyond the
  bucket size failed with `bad string reference: bucket N, offset O,
  length L` (5 of 1432 rows in a real HLTau MS HISTORY table). The write
  path already chained correctly.

## [3.8.35] - 2026-10-21

### Fixed

- **`addcols` + `flush`/`close` extends the table in place instead of
  rewriting it** (issue #22).  Adding a column made the flush regenerate the
  whole table (`materialize_all` + `create_table`): every cell of every
  column in memory and every data file rewritten.  On a real MeerKAT MS
  (682651 rows x 314 chan, 15 GB) adding killMS's `IMAGING_WEIGHT` took
  21.5 s and 31.7 GB peak RSS (UVWDT + putcol: 19.4 s, 31.0 GB); python-casacore
  needs ~0.2 s.  The flush now writes each new column's data manager beside the
  existing ones (fresh sequence number, casacore naming), syncs the files, and
  replaces `table.dat` last and atomically, so an interrupted flush leaves the
  old table readable and no existing column's file is touched: 1.5 s / 2.6 GB
  for `IMAGING_WEIGHT`, 0.24 s / 0.22 GB for UVWDT.  A column joining an
  existing StandardStMan group rebuilds only that manager (under a new
  sequence number, the old files removed after the swap).  Layouts not handled
  (a column joining an IncrementalStMan group, a tiled group that exists
  already, a big-endian table, any flush after `removecols`) keep the
  whole-table rewrite.  `WritableTable::full_rewrites()` is now public.
  Tests: `crates/casacure/tests/addcols_in_place.rs`,
  `tests/test_addcols_in_place.py` (incl. interop with python-casacore and a
  peak-RSS bound).  A failure part-way through the in-place add (a full disk
  on a data file or on `table.dat`) leaves the old table readable, removes
  the files written so far, and keeps the caller's written cells so a retry
  writes them; the new files and the `table.dat` rename are fsynced via the
  directory too.
- **The measures accuracy test no longer depends on the installed
  `astropy-iers-data` release.**  Past the end of casacure's bundled EOP
  series (2027-05-22) both libraries extrapolate UT1−UTC, and astropy's
  extrapolation is its newest IERS file's last value, refreshed weekly: from
  `astropy-iers-data` 0.2026.10.12 on, `test_azel_matches_astropy_over_a_century`
  failed its 0.2″ check at 2096 (0.23″, then 0.47″) with casacure unchanged.
  There astropy is now given casacure's documented constant
  (`delta_ut1_utc = −0.147817 s`), so the test compares the transforms: the
  worst separation over 1926–2126 is 0.026″ with the 10-05, 10-12 and 10-19
  data alike.  `MEASURES_ACCURACY.md` notes why.
- **`removecols(X)` then `addcols(X)` starts X from its default** instead of
  inheriting the removed column's data (the whole-table rewrite matched the
  new column to the old one by name, and a write handle read it back
  before the flush).

## [3.8.34] - 2026-10-11

## [3.8.33] - 2026-10-11

### Fixed

- **A `SPEC.DEFAULTTILESHAPE` on a variable-shape column created at 0 rows
  no longer fails the create.**  skarabina's flag-version tables
  (`save:imported`) are a `TiledShapeStMan` FLAG column declared `ndim: 2`
  with no shape, created at `nrow=0` with a dminfo whose tile shape is
  shorter than the cells written later — and 3.8.32's dminfo-on-create
  validation rejected the tile against the not-yet-existing cells
  (`unsupported tile shape [2511, 1] for cells of shape []`), failing every
  skarabina run at its first stage-0 op.  casacore defers the hypercube
  until the first `setShape`; the TSM writers now defer the requested tile
  the same way (the derived whole-cell layout is written and the request
  stays in the column descriptor for the paths that have a shape).  Test:
  `tests/test_dminfo.py::test_tile_shape_deferred_on_a_zero_row_variable_
  shape_column`.

## [3.8.32] - 2026-10-10

### Fixed

- **`table()`, `default_ms()`, `tablecopy()`/`copy()` and
  `default_ms_subtable()` honour their `dminfo` argument** (issue #20).
  All four creation paths accepted `dminfo` and silently dropped it, so a
  caller asking for tiled storage got StandardStMan columns with no error —
  and no test could build a tiled fixture through casacure (the DDFacet
  chunk reader fell back to the slow per-cell path for FLAG on any
  casacure-created MS). The application now goes through one core
  implementation (`tabledesc::apply_dminfo`, shared with `addcols`): a flat
  `{TYPE, NAME, SPEC}` record covers every column, a `getdminfo()`-shaped
  mapping applies per `COLUMNS`, and a `makedminfo(tabdesc, dmgroup_spec)`
  entry (keyed by group, no `TYPE`/`COLUMNS`) refines the columns that
  already declare that group. `SPEC.DEFAULTTILESHAPE` is honoured end to
  end — `ColumnDesc` carries the requested tile shape, the TSM writers lay
  it out (including cell-splitting tiles, which dask-ms's `_fit_tile_shape`
  produces for wide rows and real casacore writes natively; casacore reads
  the result byte-compatibly, verified by the cross-implementation gate),
  row growth regenerates headers with it, and a reopen re-derives it from
  the stored header so a later rewrite re-tiles identically. `SEQNR` and
  the cache-sizing SPEC fields are accepted and ignored; an unsupported
  manager, a SPEC field creation cannot honour (`HYPERCUBES` above all) or
  a named column the description lacks raises (`ValueError`/`KeyError`) —
  the silent fallback was the bug. `tablecopy(deep=True, dminfo=...)` is
  casacore's storage conversion: the copy's columns are read back and
  regenerated under the requested managers, keywords and subtables
  preserved. Tests: `crates/casacure/tests/dminfo_create.rs` (apply forms,
  fail-loud matrix, tiled create/read-back, cell-splitting round trip with
  `getcol_raw_bits` equality, growth, deep-copy conversion) and
  `tests/test_dminfo.py` (the issue's reproducer, `default_ms`/
  `default_ms_subtable`/`tablecopy`/`copy`, `makedminfo` round trip,
  reopen-rewrite tiling stability, fail-loud).

- **`getcell` conforms a stored cell to the column's declared ndim, as
  python-casacore does** (issue #19). For a cell stored with extra leading
  length-1 axes — a `(1, N)` array in an `NDIM=1` column, which dask-ms's
  `SPECTRAL_WINDOW` fixture writes through `putvarcol` — python-casacore's
  `getcell` reads back `(N,)` while `getvarcol` keeps the stored `(1, N)`
  shape; casacure returned the stored shape from both, so dask-ms's
  exemplar check (`'ndim=1' in column descriptor doesn't match shape of
  exemplar=(1, 8)`) dropped `CHAN_FREQ` from every read of a
  casacure-created table. `getcell` now strips leading length-1 axes down
  to the declared ndim (declared `ndim <= 0` is casacore's "no declared
  dimensionality": untouched). Both backends now answer the identical
  table with identical `getcell` shapes, the dask-ms 0.2.32 suite passes
  227/227 against the casacure shim including `test_row_grouping`, and
  `tests/test_dminfo.py` pins the semantics (getcell conforms, getvarcol
  keeps the stored shape).

## [3.8.31] - 2026-10-09

### Fixed

- **A read-only handle on a table with a missing or short `table.lock`
  failed on its 26th operation** (`RuntimeError: pread`, issue #17). The
  `AutoLocking` yield check (`LockFile::inspect_has_waiter`) is the one
  request-list reader that did not go through the EOF tolerance 3.8.19
  gave `get_info`: a byte-level copy's missing lock file is served by a
  `/dev/null` fd (whose pread is a hard EOF), and a lock file shorter
  than its 4-byte request-list count (e.g. one made by `default_ms`'s
  `NoLocking` create) read past the end. A missing lock file now reports
  "no waiter" without touching the file, and a short request-list area
  reads as zero waiters — both are legitimate lock-file states, as
  `acquire`/`get_info` already treat them. Found by the dask-ms backend
  re-test (issue #7): `tests/test_locking.py` gains a two-case
  regression (removed / truncated lock file, 30 read-only `getcol`
  calls) and `crates/casacure/src/lockfile.rs` gains the matching unit
  tests.

### Tests

- **The write-scaling time bound is immune to host load.**
  `test_new_table_write_time_is_linear_in_the_rows` compared wall time
  only, and a loaded host — a co-tenant container, memory pressure, page
  reclaim — inflates wall time arbitrarily: the release gate failed once
  at 0.85 s -> 38.79 s for the same code whose own CPU cost scaled 4x, and
  passed on an idle re-run. The writer child now reports its CPU seconds
  (user+sys, every dask worker thread) next to wall, and the check fails
  only when *both* signals say the cost grew superlinearly (a flush that
  regrows the table re-encodes every buffered cell, so it inflates both),
  warning instead when it passes on CPU alone; a pair that fails the bound
  is re-measured with fresh tables and the per-signal minimum kept, since
  load only ever adds to a run. Two deterministic tests pin the
  loaded-wall-time verdict and the re-sample.

## [3.8.30] - 2026-10-09

## [3.8.29] - 2026-10-09

## [3.8.28] - 2026-10-09

### Fixed

- **`query()`/`sort()`/`select()` return a casacore-style *reference table*:
  a row order over the source, no cells copied** (issue #16 — the "memory
  balloon" on the DDFacet SSD leg).  Until now every selection materialised
  the selected cells as heap `RecordValue` trees and wrote them to a temp
  table: on the ssd0000.MS killMS case (130 500 rows, DATA 4x4 complex64)
  one `t.query(...).sort("TIME")` peaked at **2.48 GiB** (the issue measured
  2.05 GiB held per distinct selection before the 3.8.27 trim), and every
  distinct `(path, query, sort key)` paid it again.  The same repro now
  peaks at **0.046 GiB** — five live handles, `nrows()==130500` each — and
  writes no `casacure-taql-*` directory at all.  The row order is one
  `Vec<u64>` per result, composed through chained `query()`/`sort()`, and
  every read API (`nrows`, `getcol(np/slice/slicenp)`, `getcell(slice)`,
  `getvarcol`, `t[row]`, keywords, `getdminfo`, …) maps its rows onto the
  source, so a reference table is a snapshot of exactly the rows it selects.
  Reads got faster with it: DDFacet's whole-cell `getcolslicenp` chunk reads
  through a sorted handle run **16x** faster than against the materialised
  copy (0.036 vs 0.573 s for 300 chunks of ssd0000.MS DATA) because they go
  straight to the source's tiled column, and ISM scalar chunk reads
  (TIME/ANTENNA1/2) are 1.4x faster.  Statements that cannot be a pure row
  selection (computed columns, `UNIQUE`, `GROUPBY`, `SELECT ... INTO`,
  mutating TaQL) still materialise exactly as before, as does `taql()`.
  The 3.8.27 `malloc_trim` stays as a safety net for those paths.
  Reference tables are read-only, which matches casacore when the source is
  read-only and, where casacore would route the write through the row order,
  turns a pre-#16 **silent data loss** (writes through a `query()` result
  went into a discarded temp copy — killMS's
  `GiveMainTable(readonly=False)` + `putcol` path) into a loud error naming
  the source table; see `DIFFERENCES.md` for the `name()`/writability
  details.  `copy()` on a reference table copies the selected rows (it
  materialises on demand), mutating TaQL against one is refused instead of
  editing its source, and `column_source()` fails loudly if a read path ever
  forgets to map its rows.

- **The memory tests no longer report the pytest parent's resident set as a
  worker's peak.** `tests/test_memory_chunking.py`'s harness forks a worker
  and polls its `VmHWM`, but a child inherits the parent's high-water across
  `fork` (`dup_mm` seeds it with the current RSS) and only resets it at
  `execve`, so a poll landing in that window recorded the pytest process's
  footprint and clamped every worker in the suite to it. With a heavier suite
  parent that made `test_flagging_write_respects_chunk_size` read real
  casacore at 198.9 MiB @2000 vs 198.7 MiB @50000 — the parent's number in
  both — hiding the chunk-size scaling it asserts, and `invoke test` failed.
  Polling now starts only once the child's `/proc/<pid>/cmdline` shows its
  own argv (a trivial worker measured 371 → 72 MiB under a 300 MiB-ballast
  parent), with a regression test that keeps a 200 MiB ballast for the rest
  of the module.

## [3.8.27] - 2026-10-08

### Fixed

- **`SELECT`/`sort` results and handle closes return freed glibc arena pages
  to the OS** (`malloc_trim(0)`): TaQL results are materialised as heap
  `RecordValue` trees -- GiBs on a real MS -- and those allocations land in
  the *calling thread's* glibc arena, whose freed pages glibc never gives
  back.  With DDFacet's pool threads each sorting its own selection, the
  retained arena high-water marks summed to ~30 GiB over an imaging run (the
  "memory balloon" the meerkat_imaging pre-release gate measured at 37-54 GiB
  RSS against python-casacore's 8 GiB).  Reproduced minimally: 5 threads x 1
  sort each retained 10.2 GiB where one thread reused 2 GiB; with the trim it
  holds 0.12 GiB.  The deeper fix -- a non-materialising sort that returns a
  row order like casacore's -- was delivered in the `[Unreleased]` section
  above (issue #16); this trim remains as the safety net for the paths that
  still materialise (generic `taql()`, computed projections).

## [3.8.26] - 2026-10-08

### Fixed

- **`getcolslicenp` fills the buffer straight from the data files when the
  slice covers the whole cell** (the DDFacet chunk-reader shape,
  `cs_tlc=(chan0, 0) .. cs_brc=(chan_last, ncorr-1)`, step 1, and the
  negative/empty whole-cell idioms): one memcpy per row through the
  `getcol_raw` machinery instead of a heap `RecordValue` per row converted
  element-by-element through `fill_flat`'s dtype match.  Measured on
  ssd0000.MS DATA (435 rows, 4x4 complex64): 0.70 -> 0.025 ms/call
  (python-casacore: 0.03).  DDFacet's stage-4 chunk reads had been paying
  the per-cell path on every DATA/FLAG read, serialising the CF thread pool
  behind the GIL -- the full 3GC SSD leg ran ~50x slower and ballooned to
  ~54 GiB RSS (found by the meerkat_imaging pre-release gate, 2026-10-07/08).
  Partial slices keep the per-cell path; data is bit-identical
  (ImagingWeights caches compared across 60 channels).

- **`invoke release` no longer times out waiting for the publish
  workflows.** `gh run list`'s `--workflow` flag is a single value, so
  passing `ci.yml` and `publish-python.yml` together silently kept only the
  last one: the wait loop never saw two workflow names and raised
  `no CI/publish run appeared for vX.Y.Z in 300 s` even when everything had
  gone green — which is exactly what v3.8.25 hit, with the tag's CI, the
  PyPI upload and the crates.io publish all green. Each workflow is now
  queried on its own (the tag's `ci.yml` run is waited for as well), and a
  run that completes *without* succeeding (cancelled, timed out) fails fast
  instead of spinning until the one-hour timeout.

## [3.8.25] - 2026-10-07

### Added

- **No more `casadata` dependency for measures** (ratt-ru/QuartiCal#330):
  IERS UT1−UTC and polar motion ship with the library via the
  `celestial-eop-data` crate (`finals2000A`, MJD 41684 … 61547, with
  the constants astropy falls back to outside it), and the Earth's
  ephemeris is a Keplerian model, so no external data files are read at
  runtime.  The astrometry engine is panic-free from MJD 0 to 150 000.
- **`MEASURES_ACCURACY.md`** — the accuracy contract, the model, the bundled
  data and the documented differences from casacore.
- **`tests/test_measures.py`** — the executable contract: casacure vs
  astropy over 1926–2126 (every 10 years × 3 sites × 6 fields), issue #15,
  posangle, round trips, the IERS-prediction window, and casacore parity
  including the proof that casacore's `AZEL` uses the geocentric latitude.
  `scripts/make_measures_refs.py` regenerates the astropy values pinned in
  the Rust tests.
- **A `.[dev]` extra** (`astropy`, `skyfield`, `pytest`): astropy is the
  reference implementation the accuracy tests measure against, skyfield is
  the algorithm model used while writing the port.

### Changed

- **`AZEL` and `AZELGEO` both use the geodetic observer latitude** (the
  astropy truth), so casacure no longer reproduces casacore's geocentric
  `AZEL` horizon — see `DIFFERENCES.md`.
- `casacure::measures::gmst_deg` is the IAU 2006 GMST on UT1 (astropy's
  `Time.sidereal_time("mean")` to 4e-5″) instead of the IAU 1982 UTC
  formula.
- New Rust dependencies: `sofars` 0.6 (MIT, SOFA algorithms) and
  `celestial-eop-data` 0.1 (MIT/Apache-2.0, IERS data); both pure Rust, so
  wheels still build without a C toolchain beyond the existing ones.
- **The release procedure is `invoke release`** (`tasks.py`): the Docker CI
  gate, version bump, tag, push and publish-wait in one command; do not
  hand-tag. It now stamps `CHANGELOG.md` itself — the accumulated
  `[Unreleased]` entries move beneath the new `## [X.Y.Z] - <today>`
  heading, with a fresh empty `[Unreleased]` left on top (idempotent, and a
  hand-written section wins) — and warns when `--no-bump`/`--version X.Y.Z`
  tag a version that has no section. The pre-release gate also re-runs the
  measures casacore-parity contract (below) inside the image, and CI runs it
  without the shim so real python-casacore is visible.

### Fixed

- **Fixture-dependent tests skip cleanly when `tests/fixtures/` is absent**
  (the free-threaded CI job, or a bare checkout): the image modules declare
  what they read (`CASACORE_FIXTURES = ("image.image", "image.fits")`) and
  `tests/conftest.py` turns a missing casacore-written fixture into one
  clear skip instead of 34 failures, 58 errors and a red job. With the
  fixtures generated the suite is unchanged (450 passed / 37 skipped /
  3 xfailed); without them it is 220 passed / 270 skipped / 0 failed.
- **`casacure.measures` J2000 <-> `AZEL`/`AZELGEO` is now astropy-accurate
  (issue #15).** The old conversion had an inverted first-order precession,
  no nutation, no UT1 (it used UTC as if it were UT1), no annual/diurnal
  aberration and no polar motion; near the zenith that cost up to ~2° of
  parallactic angle. It is replaced by the IAU SOFA/ERFA stack — IAU
  2006/2000A precession-nutation, Earth rotation angle on UT1, annual and
  diurnal aberration, solar light deflection and polar motion, refraction
  off, matching astropy's `AltAz` defaults — evaluated through the pure-Rust
  [`sofars`](https://crates.io/crates/sofars) port in the new
  `casacure::astro` module. The forward and inverse paths share one
  astrometry context (as SOFA's `atco13` does) and round-trip to ~1e-13 rad.
  For the issue's case casacure now returns az −47.701503°, alt
  +86.855931°, PA 133.551306°: 0.005″/0.09″ from astropy and 0.55″/2.2″ from
  casacore's `AZELGEO`, where the old code was 1837″/121″ and 29′ out.

## [3.8.24] - 2026-10-06

### Added

- **`casacure.images` — the `pyrap.images` surface DDFacet and killMS use
  (issue #14).** The `image` class opens CASA image tables (one-row
  TiledCellStMan tables whose coordinates/beam/units live in keyword
  records) and FITS primary-image cubes through the same object: getdata,
  putdata, coordinates (the pyrap dict layout, the get/set
  increment/referencevalue/referencepixel surface, and the `_csys`
  attribute MyCasapy2bbs reads), toworld/topixel (zenithal SIN, verified
  against casacore to 3e-16 rad), imageinfo (restoring beam from keyword
  records or BMAJ/BMIN/BPA), shape/name/unit/miscinfo, saveas, tofits and
  regrid (bilinear over the given axes; the identity regrid ModMosaic's
  stacked facets use is bit-exact). Creation (`image(imagename=, shape=,
  coordsys=)`) reproduces casacore's default image template probed
  field-for-field, so what casacure writes, real casacore opens —
  verified bit-exactly in both directions, including world coordinates.
  Under it: **TiledCellStMan read support** (the CASA-image storage
  manager: every row's cell is its own cube), and a hand-rolled FITS
  reader (cards, BITPIX 8-64 + BSCALE/BZERO, mmap + bulk endian
  conversion, native dtype preserved) — no new dependencies. The
  ground-truth probe is `scripts/probe_pyrap_images.py`; fixtures
  `image.image`/`image.fits`/`tsmcell.tab` extend `make_fixtures.py`;
  `tests/test_images.py` passes with real python-casacore in the loop.
  DDFacet (all 35 `pyrap.images` imports) and killMS
  (`Simul/MakeModelImage.py`, its last one) now run on it — verified in
  the checkouts: ModFitPSF's FindSidelobe, ClassCasaimage's
  create/mutate/recreate/setdata/ToFits, MakeMask-style beam/topixel
  flows, ModMosaic-style regrid, and killMS's MakeModelImage
  end-to-end. Also fixed on the way: a record-writer bug where an
  in-place mutation of a nested keyword record left the parent's cached
  sub-description stale, producing a desynchronised encoding casacure
  itself could not read back.

### Added

- **`tasks.py` + `Dockerfile`** — release orchestration in the spirit of
  `../meerkat_imaging/tasks.py`: `invoke test` builds the pre-release image
  and runs the full CI gate locally (cargo test / fmt / clippy / maturin
  build / `PYTHONPATH=tests/shim pytest tests/` with real python-casacore
  available); `invoke release` runs the gate, commits the release, tags
  `vX.Y.Z`, pushes, and waits for `publish-python.yml`/`publish-rust.yml`
  to go green. `--sanitizers`/`--freethreaded`/`--all-jobs` reproduce the
  `tsan` and `freethreaded` CI jobs too. A CI failure on a release tag is
  now a local failure the operator sees first.
  `invoke release` bumps the patch version and generates the tag by
  default (`--no-bump` to tag the tree's current version as-is,
  `--version X.Y.Z` to tag an explicit version and imply `--no-bump`).
  The protocol is documented in README.md § Releasing.

### Fixed

- **`table::tests::a_read_only_block_is_named_in_the_storage_error` skips
  under root** — the test relies on `chmod 0444` denying writes, which root
  ignores; it now returns early with a note when `geteuid() == 0` (the
  Docker release image runs as root; CI's ubuntu runner does not).

## [3.8.20] - 2026-10-06

### Fixed

- **`table.getcolslice` / `getcolslicenp` accept the legacy 5-argument form**
  — `(column, blc, trc, startrow, nrow)` (the form `test_subcell_tiles.py`
  and earlier callers use) in addition to python-casacore's
  `(column, blc, trc, inc=[], startrow=0, nrow=-1, rowincr=1)`. A positional
  `inc` that is an integer is taken as `startrow`. This is a fix for the
  regression 3.8.19 introduced by inserting `inc` before `startrow` in the
  positional order.

## [3.8.19] - 2026-10-06

### Added (DDFacet / killMS port preparation)

- **`casacore.tables.addImagingColumns(msname, ack=True)`** and
  **`removeImagingColumns(msname)`** — the `casacore/tables/msutil.py`
  helpers killMS's `ClassMS.PutCasaCols` calls. They add `MODEL_DATA` /
  `CORRECTED_DATA` (clones of `DATA`'s descriptor, each in its own
  data-manager group) and `IMAGING_WEIGHT` (1-dim float `[nchan]`), and set
  `MODEL_DATA`'s `CHANNEL_SELECTION` keyword (`int32 [[0, nch], ...]` per
  SPW, from `SPECTRAL_WINDOW.NUM_CHAN`). Implemented on the shared writable
  backing, so live `table` handles see the change immediately.
- **`casacure.measures`** — the seven-call `casacore.measures.measures`
  subset DDFacet's `ClassFITSBeam` and `GiveDate` use: `measures()`,
  `direction`, `position`, `epoch`, `do_frame`, `posangle`, `measure`,
  `get_value`. Semantics pinned to real python-casacore 3.8.1 (`epoch('utc',
  q)` treats `q` as days since MJD 0; `posangle` converts `m1` to `m0`'s
  refer then computes the great-circle PA; `measure(d, 'AZELGEO')` uses the
  frame's position+epoch and returns azimuth as `az_east + pi`). The sky
  transforms are analytic (IAU 1982 GMST + first-order precession) and
  match real casacore to ~10–20 arcsec — far finer than DDFacet's
  parallactic-angle sampling granularity.
- **`casacure.quanta` date-string parsing** — `quantity("2017-04-01T12:00:00")`
  and the other ISO8601 forms now parse to an MJD-day quantity (casacore's
  `MVTime` parse), so DDFacet's `TimeRange` option works.

### Fixed

- **`table.addcols` accepts all three documented descriptor forms** — the
  `maketabdesc` `{colname: desc}` form, the `make*desc` `{'name', 'desc'}`
  form, and the `getcoldesc` + `'name'` form (mirroring python-casacore's
  `table.addcols` wrapper, which unwraps via `maketabdesc`/`makecoldesc`).
  A cloned tiled column is given its own data-manager group (two array
  columns in one `TiledColumnStMan` group are rejected: "one array column
  per group").
- **`table.getcolslice` / `getcolslicenp` accept `inc` and `rowincr`**
  (python-casacore's signature), and the per-dimension step is honoured —
  DDFacet's `cs_tlc/cs_brc/cs_inc` tuple-slice convention (`Data/ClassMS.py:
  1022-1032`) now round-trips exactly.
- **`table()` strips the `"Table: "` prefix** from a keyword value passed as
  the table name (python-casacore's `_remove_prefix`), so
  `table(t.getkeyword('SPECTRAL_WINDOW'))` opens the subtable.
- **Keyword arrays round-trip as numpy arrays** (`getkeyword`/
  `getcolkeywords` return `np.int32([[0, 4]])`, not a `{shape, array}` dict),
  matching python-casacore. `pyobject_to_record` accepts `int32`/`f32`/`bool`
  numpy arrays in addition to the previous `f64`/object forms.
- **A short `table.lock` no longer breaks `open_for_update`** — `get_info`
  treats a lock file that has never held a sync record (e.g. one made by
  `default_ms`'s `NoLocking` create) as "no sync record" instead of
  propagating the EOF as a storage error.
- **TaQL result tables carry the source table's keywords** —
  `t.query(...).sort('TIME').getkeyword('ANTENNA')` returned `None` (or a
  path relative to the result's scratch dir); python-casacore's reference
  tables keep the source's keywords. `TaqlTable` now carries
  `source_keywords` (subtable names resolved to absolute paths against the
  **source** table's directory) and `taql_result_to_table` copies them to
  the result's `desc.keywords`. This is the `t.query(TaQL).sort('TIME')`
  chain DDFacet's `GiveMainTable` and killMS's `ClassMS` use
  (`ClassMS.py:894`: `table(table_all.getkeyword('ANTENNA'))`).
- **`table.__getitem__` accepts a row number** — `t[0]['TIME_RANGE']` (used
  by `ClassMS.get_obs_details`) returns `{colname: value}` for that row,
  matching python-casacore's `tablerow._getitem`; a string key is still a
  column name.
- **`table.__len__`** — `len(t)` -> `nrows()`, matching python-casacore.


## [3.8.17] - 2026-10-03

### Added

- **`table.removerows(rownrs)`** — the python-casacore row-removal API, the
  last table-lifecycle method the binding lacked (`python-casacore` does not
  work on arm64, so its absence blocked casacure-only consumers: skarabina's
  `--split` reduces the copied FIELD/SOURCE subtables with `removerows`).
  Row numbers address the table as it stands — any order, a row named twice
  removed once — and survivors renumber in order, immediately for reads and
  on the next flush (`close()`) for the files. A lazy writable open buffers
  only written rows, so the call first materialises the whole table into the
  cell store as session writes (the `WritableTable::from_table` pattern the
  taql `DELETE` path uses): the store must out-rank the pre-removal on-disk
  rows for merged reads and for `materialize_all`, which would otherwise
  answer with rows at their old positions. Costs one table's worth of
  memory for the duration — row removal rewrites the table anyway. Rows out
  of range and read-only handles raise, as python-casacore's contract has
  them (casacure's `ValueError`s).

### Fixed

- **`table.addcols(coldesc, dminfo)` honours `dminfo`** — it was accepted
  and dropped (`let _ = dminfo`), so a column added with an explicit storage
  manager landed in the table's default group instead of its own block file.
  Both casacore shapes now assign the new columns' manager, which the
  flush's `create_table` turns into one block file per group: python-casacore's
  flat `{TYPE, NAME, SPEC}` record (applies to every column of the call —
  how skarabina's `--write-changed-only` sharing fixture lays a real-MS
  layout out), and dask-ms's `getdminfo()`-shaped mapping, whose `COLUMNS`
  name the target columns. An unsupported `TYPE`, or a `COLUMNS` entry
  naming a column that is not being added, raises at `addcols` — not at the
  `close()` that flushes. `SPEC`/`SEQNR` are not carried: casacure derives
  the storage spec from the column shape and records it in the file it
  writes (a TSM's tile shape among them), which is what casacore reads back.
- **A read-only open is no longer refused when a writer's flush failed.**
  A process-shared backing that could not be flushed (a read-only block —
  exactly what `skarabina --write-changed-only` leaves hard-linked into its
  output, whose writer's `close()` correctly raises `Permission denied`)
  stayed dirty, and the *next* open of that directory — including a plain
  read — re-attempted the flush and raised, so a table could not even be
  read back in the process that failed to write it. The writer's
  `flush()`/`close()` still raises (and keeps the writes pending, so a
  chmod-then-retry can persist them); a reader now falls back to the
  on-disk state, which is the last state the writer actually persisted —
  what python-casacore's file-visible tables show in the same situation.

## [3.8.16] - 2026-10-02

### Fixed

- **A same-process reader could crash or read misaligned garbage while a
  writer flushed.** Whole-file rewrites (a full-table regrowth, a
  preserving flush's column rebuilds, a TSM grown header, the `table.dat`
  row-count patches) wrote data files in place — truncate then write —
  while every read handle of the table holds those files memory-mapped: a
  page fault past the truncated end is a SIGBUS, a fault during the rewrite
  serves bytes at the new file's offsets through the old mapping (a reader
  saw row 79 come back as `original-row-77`). Every whole-file write now
  stages a uniquely-named temp file next to the target and `rename`s it
  into place (`datafile::write_atomic`): a mapping follows the inode, so an
  open snapshot keeps the file it captured and a concurrent opener sees the
  whole old or the whole new file. `create_table` no longer deletes files
  it is about to replace, so a concurrent open never finds one missing.
- **In-place patch writes could tear a cell mid-decode.** The StandardStMan
  bucket patches, the TiledColumnStMan tile-run patches and the array-file
  record rewrites change bytes of the mapped inode itself (their cost must
  track the written chunk, not the column — see `tests/flush_cost.rs`), so
  a reader decoding a cell while the write was in flight observed a
  half-written cell; a cell straddling a page boundary tore when its two
  pages faulted to either side of the write (a reader saw a float array
  whose first four elements were the old values and last two the new).
  Patch write phases now hold the table directory's flush gate
  (`flushgate`, a per-directory RwLock) for writing and every read that
  decodes cells (`Table::getcell`/`getcol`/`getcol_raw`/`getcol_raw_bits`
  and `read_table_dir`) holds it for reading, so a reader observes each
  cell wholly before or wholly after a patch — casacore's unlocked-reader
  semantics, minus the tearing.
- **`putcol` could deadlock the process under dask's threaded scheduler.**
  The batch store held the shared cell-store mutex across its
  `py.detach(...)`, whose end re-attaches the GIL: a thread waiting for the
  GIL there deadlocks against any thread that holds the GIL and wants the
  store (another handle's `putcol`/`flush`, an `open` joining the shared
  backing, even `col_index`'s descriptor lookup). Found by
  `tests/test_threading.py::test_parallel_column_writes_merge_into_one_table`
  (all four writers wedged on futexes). The store is now locked inside the
  detach and no Rust lock is held across a GIL re-acquire; a batch that
  fails mid-way also keeps its already-written cells pending for the next
  flush instead of silently dropping them (`dirty` was never set on that
  path).

### Added

- **Multi-threaded tests, in both languages** — until now no test in the
  repo ran casacure code on two threads, although `Table` is documented
  `Send + Sync` ("safe across dask's threaded executor") and the bindings
  release the GIL around reads and whole `putcol` batches.
  `crates/casacure/tests/thread_safety.rs` pins the core contracts: the
  `Send`/`Sync` bounds, concurrent readers on one shared snapshot,
  concurrent lock-file attaches landing on one shared instance, and reader
  snapshots surviving concurrent SSM/TSM/string flush cycles.
  `tests/test_threading.py` drives the Python surface: parallel readers
  through one handle, four threads' chunked column writes merging through
  the process-wide write registry, a read handle overlapping a writer's
  flushes, and concurrent `taql()` queries racing the scratch-directory
  registry. CI now runs on pushes to `main` and pull requests (it used to
  run only on release tags) and gains a ThreadSanitizer job (the `casacure`
  suite under `-Zsanitizer=thread`, which passes with zero reports).
- **Free-threaded CPython actually runs without the GIL.** The module now
  declares `Py_MOD_GIL_NOT_USED` (`#[pymodule(gil_used = false)]`, and the
  hand-built `tables`/`quanta` submodules likewise), so a no-GIL 3.14t
  interpreter no longer re-enables the GIL on `import casacure` — until now
  the free-threaded wheels shipped in the build matrix silently ran with
  the GIL back on (`RuntimeWarning: The global interpreter lock (GIL) has
  been enabled...`). With the GIL gone the pyo3 layer's Rust locks are the
  only protection, and that is exactly what the new threading tests
  exercise: `tests/test_threading.py` plus the full suite pass on
  free-threaded 3.14.6, 30/30 repeated runs, and a CI job now installs
  3.14t via `uv`, asserts the GIL stays disabled across the import, and
  runs the suite GIL-free.

## [3.8.15] - 2026-10-01

### Fixed

- **TaQL query results piled up in the temp directory.** `taql()` (and
  `table.taql()`) materialise a result as a table under the temp dir
  (`casacure-taql-<pid>-<nanos>`), where casacore keeps it as a reference
  table or a scratch table deleted on close -- and nothing ever removed them;
  the process-wide write registry also held each result for the life of the
  process. A pipeline host's `/tmp` (a RAM tmpfs) had collected 848 of them,
  710 MB, up to 85 per process. A result's directory is now removed when its
  last handle is dropped, by an `atexit` hook for results still referenced at
  interpreter exit (dask-ms caches table proxies for the whole process), and
  by a sweep at the first TaQL call of a process of directories left by dead
  processes (only if older than a day, so a `/tmp` shared across pid
  namespaces cannot lose a live table). Tables TaQL is told to create
  (`CREATE TABLE`) are the caller's and are kept.
- `casacure.run_tests()` (the self-test) and the Rust test helpers removed
  none of their temporary tables (`cargo test` left ~93 directories a run);
  they now clean up after themselves.

## [3.8.14] - 2026-09-29

### Fixed

- **Tiled columns whose tiles are smaller than the cell could not be read or
  written** (`tiles smaller than the cell are not supported (cube [2, 79,
  682651], tile [2, 8, 65536])`). casacore tiles every axis of a hypercube,
  and dask-ms tiles channel axes at <= 64 channels, so every MS written by
  dask-ms/skarabina stores DATA, FLAG, WEIGHT_SPECTRUM, ... this way (and
  tricolour, reading and writing FLAG through dask-ms, died on them).
  TiledColumnStMan and TiledShapeStMan cells that span several tiles (edge
  padding included, every element type, bit-packed Bool, both endians) are
  now read (`getcell`/`getcol`/`getcolnp`/`getcolslice` and the raw bulk
  paths) and patched in place on write (`putcol`/`putcell`/`putcolslice`),
  leaving the tile layout unchanged. The single-tile layout keeps its
  contiguous fast path.
- **Multi-cube TiledShapeStMan columns read cube 2+ from the wrong file.**
  casacore gives every extensible hypercube (one per cell shape) its own tile
  file (`table.f<n>_TSM1`, `_TSM2`, ...); casacure opened only the first. All
  of a column's tile files are now opened and each cube reads (and is patched)
  in its own file.

## [3.8.13] - 2026-09-27

### Fixed

- **A table re-created at the same path in one process was served the old
  table's state.** Two per-process registries keyed by path outlived a deleted
  table: the shared `table.lock` instance (a new table's handles synced against
  the deleted lock file; `default_ms` at the path could fail with
  `table.lock: pread`) and the Python binding's shared writable backing (a new
  writer resumed from the old table's cells, e.g. the old row count). Entries
  are now checked against the directory / lock file actually at the path
  (device + inode, pinned by an open fd so the inode cannot be recycled) and
  replaced when it changed. Handles opened before the delete keep the old
  table, as in casacore. Seen via dask-ms, whose cached table proxies keep old
  handles alive when an MS is rebuilt under the same name.
- **Undefined variable-shape string array cells broke the next rewrite.** Rows
  added to a table with such a column (MS `OBSERVATION` `LOG`/`SCHEDULE`,
  `FEED` `POLARIZATION_TYPE`) were written as 0-dimensional cell content whose
  empty shape decoded as one element, so the next string write + flush failed
  with `bad string reference: bucket 0, offset 8, length 0`. Undefined cells
  are now written as casacore's zero-length "no array" reference, a
  zero-length reference reads as an empty array, and 0-dimensional content
  decodes as no elements (tables written by 3.8.12 stay readable).
- `getcol` over string array cells holding fewer strings than the column's
  cell shape (e.g. undefined cells) panicked with an index out of bounds; the
  missing strings are now `""`, as numeric cells are padded with their default.
- `casacure.__version__` was a hardcoded string (still `3.8.3`); it now comes
  from the Cargo package version.

### Tests

- Regression tests for each fix: re-creating an MS with `default_ms` while old
  writable handles are alive, the lock-file registry across a re-created
  directory, undefined string array cells surviving a rewrite (and `getcol`),
  0-dimensional string array content, and `__version__` against the installed
  package metadata.

## [3.8.12] - 2026-09-27

### Fixed

- **The auto-locking yield inspected every ~625 operations instead of 25.**
  The Python auto-locking tick kept its own 25-operation counter in front of
  `LockFile::inspect`, which applies casacore's exact throttle itself; the two
  counters multiplied, so an `AutoLocking` reader held its read lock far longer
  than casacore would while another process was waiting. The tick now delegates
  all throttling to `LockFile::inspect`.
- Three TaQL assertions comparing `Vec<i64>` against a bare `[]` were ambiguous
  under rustc 1.98's inference (serde_json's `PartialEq<Value> for i64` is an
  alternative candidate) and failed compilation on the first recompile with the
  new toolchain; the element type is now explicit.

### Tests

- Ten new locking tests: the acquire/release state machine's writer-protection
  guards, the inspect/waiter throttle, create-does-not-truncate, `NoLocking`
  attaching nothing, the sync record's v1/v2 boundary at `u32::MAX`; user-mode
  rest state, sync-record counter preservation on flush, a regression test for
  the stale-record-after-shrink bug, read/write handle coexistence; and an
  end-to-end auto-yield test (reader yields to a waiting writer, re-acquires
  afterwards).

## [3.8.11] - 2026-09-27

### Fixed

- **Windows builds.** 3.8.10's locking used POSIX fcntl unconditionally, so
  the Rust crate did not compile on Windows (the crates.io release is
  affected; Windows wheels were never published to PyPI for 3.8.10). The
  protocol module is now compiled per platform: Linux/macOS keep the full
  fcntl implementation, Windows attaches nothing (every lock request
  succeeds, the no-locking mode) while the sync record stays
  byte-compatible. Clippy 1.98 (CI's stable) is clean as well.

## [3.8.10] - 2026-09-27

### Added

- **casacore's locking protocol.** Tables are coordinated between processes
  through fcntl record locks on `<dir>/table.lock`, byte- and
  behaviour-compatible with casacore (`LockFile` / `TableLock`): byte 0
  carries the read(shared)/write(exclusive) lock, byte 1 the "in use" lock
  (`ismultiused`), the 260-byte request list records waiting pids, and the
  info area carries the `sync` record (authoritative `nrrow`, column count,
  change counters) casacore reads for its own resync. The Python surface
  gains the full `lockoptions` argument (`default, auto, autonoread, user,
  usernoread, permanent, permanentwait` — string or dict with
  `interval`/`maxwait`) plus `lock(write=True, nattempts=0)`, `unlock()`,
  `haslock(write=True)`, `lockoptions()` and `ismultiused()`; `lock()`
  acquires and resyncs (rows written by another process become visible),
  `unlock()` flushes then releases. Flushes run under the write lock and
  store the sync record, `create` writes a lock file (like casacore), and
  a table without one (a byte-level copy) operates lock-free exactly like
  casacore's `mustExist=False`. Reads through a `user`-locked handle
  resync on `lock()`; an `auto` reader yields its open read lock to a
  waiting writer (25-call/interval throttle) and re-acquires with a resync
  on a later operation. Blocked opens and lock waits release the GIL.
  Cross-process exclusion, reader resync and `ismultiused` are tested
  between casacure processes and against real python-casacore 3.8.1 in
  both directions (`tests/test_locking.py`,
  `crates/casacure/tests/locking.rs`).
- Fixed along the way: a whole-table rewrite (schema change, row removal)
  left the lock file's sync record at the stale row count, so the next
  open trusted it and failed reads with `row N not covered by any indexed
  bucket` (pre-existing gap, exposed by the new always-present lock
  files); every `table.lock` access now also goes through one persistent
  fd per process, since POSIX drops a process's record locks when any fd
  to the file closes.

## [3.8.9] - 2026-09-26

### Fixed

- **StandardStMan Direct array columns use casacore's inline layout.**
  casacore's `SSMDirColumn` stores the cells of a Direct (option 1,
  fixed-shape) array column inline in the bucket, like a scalar of `nelem`
  elements; Bool cells are bit-packed.  The MS schema uses it for ANTENNA
  POSITION/OFFSET and FEED POSITION, and python-casacore's `default_ms` for
  UVW too.  casacure read every StandardStMan array cell as an array-file
  reference, so it could not read the ANTENNA POSITION of a real MeerKAT MS.
  It also wrote references for Direct columns, which casacore misreads.
  Reads, writes, in-place patches and in-place growth now use the inline
  layout.  Tables that casacure <= 3.8.8 wrote with references for Direct
  columns are recognised by their bucket geometry and still read correctly;
  their first flush rewrites them in casacore's layout.
  `tests/test_direct_arrays.py` exchanges such tables both ways with real
  python-casacore; `tests/data/legacy_direct_388.tab` is a 3.8.8-written
  table.  On a MeerKAT scan the 132 columns of the MS and its subtables read
  as in casacore.  An averaged MS written through skarabina, read back by
  casacore, is identical to the one python-casacore writes.
- A zero-length variable-shape array cell (shape `[0]`, e.g. an MS SOURCE
  REST_FREQUENCY with no lines) reads as an empty array.  It used to be
  counted as one element, and the numpy reshape failed.

## [3.8.8] - 2026-09-26

### Performance

- **Writing a new table through dask-ms is bounded by the row chunk.**
  dask-ms creates the output table and then writes it chunk by chunk: rows
  appended per chunk (`addrows` + `putcol`), or all added up front
  (`addrows(nrow)`, rows with a ROWID), with a `flush` after every column.
  Each flush on a table larger than its files used to regenerate the whole
  table from buffered `RecordValue`s. Peak memory grew with the table and
  time was quadratic in it. Tables now **grow in place** (`grow.rs`):
  - TSM tile files are zero-extended (sparse) and their headers rewritten.
  - StandardStMan appends default buckets (topping up a partial last
    bucket), rewrites its index into the existing bucket chain (extended when
    it outgrows it), and appends default records for fixed-shape array
    columns.
  - IncrementalStMan re-encodes its last bucket and appends new ones.

  The chunk just written is then patched in. That patch now covers every
  storage manager:
  - StandardStMan array columns (UVW, SIGMA, WEIGHT) are rewritten in place
    when the shape is unchanged, otherwise appended.
  - IncrementalStMan re-encodes only the buckets holding the chunk.

  A dask-ms write of DATA/FLAG/WEIGHT_SPECTRUM/SIGMA/WEIGHT/TIME/... in
  2000-row chunks, peak RSS and write time (`tests/test_write_scaling.py`):

  | rows (table size) | before | now | python-casacore |
  |---|---|---|---|
  | 16 000 (23 MiB) | 242 MiB, 0.39 s | 137 MiB, 0.13 s | 188 MiB, 0.19 s |
  | 64 000 (94 MiB) | 633 MiB, 4.1 s | 169 MiB, 0.42 s | 219 MiB, 0.67 s |
  | 256 000 (375 MiB) | 1865 MiB, 57.6 s | 188 MiB, 1.45 s | 234 MiB, 2.4 s |
  | 1 024 000 (1.5 GiB) | — | 224 MiB, 6.5 s | — |

  Opening a table with `nrow > 0` from Python no longer buffers a zero cell
  per row and array column; it writes the empty table and grows it.
  Layouts that cannot be grown in place (casacore files with several SSM
  column groups, string/record cells, a casacore-tiled hypercube, ...) keep
  the whole-table rewrite.

### Fixed

- IncrementalStMan writer: rows were compared against the wrong previous row
  after the first bucket, so a value recurring there opened no interval and
  read back as the previous interval's value (a dask-ms MS lost SCAN_NUMBER
  and FIELD_ID values).
- The StandardStMan array file (`table.f{seq}i`) header stored only the low
  byte of its length. casacore appends at the stored length, so a casacore
  write to a casacure-written table overwrote array records past byte 255.
  It is now the `Int64` casacore reads.
- A 0-row TiledShapeStMan header left out its (empty) row-map blocks and
  could not be reopened.
- A tile file past 4 GiB is recorded with a TSMFile v2 (Int64) length.
- An undefined (offset 0) StandardStMan array cell and the default of a
  variable-shape array column are empty arrays of the column's type. They
  used to be a Double array and a one-element array respectively.
- `as_contiguous_bytes` panicked on an empty array cell.
- `scripts/bench_daskms_chunking.py` reports each read's own peak (the
  child's VmHWM polled by the parent); `ru_maxrss` inherited the parent's
  build-time peak.

### Known issues

- StandardStMan Direct fixed-shape array columns (option 5, e.g. the UVW of
  an MS built by python-casacore's `default_ms`) store their cells inline in
  the bucket.  casacure reads them as array-file references and fails.
  (Fixed in 3.8.9.)

## [3.8.7] - 2026-09-25

### Performance

Measured on an MS-shaped table built by real python-casacore (100k rows;
DATA complex [64,4], FLAG bool [64,4], WEIGHT float [4] on TiledShapeStMan;
TIME/ANTENNA1 on IncrementalStMan; ANTENNA2/FLAG_ROW/UVW on StandardStMan),
dask-ms-style 10k-row chunks, best of 3. Every value was verified
bit-identical against real casacore (reads), and casacure-written outputs
were read back by real casacore (writes, including untouched columns).

- **Typed `getcolnp`/`getcol` for tiled and incremental columns.** The
  borrowed-buffer read path (`Table::getcol_raw`, previously StandardStMan
  only) now serves IncrementalStMan scalars and fixed-shape
  TiledColumnStMan/TiledShapeStMan arrays, with a bit-packed variant
  (`getcol_raw_bits`) for tiled Bool; cells whose file byte order matches the
  host are one `memcpy` per row. `getcol` allocates its result array and uses
  the same path. The columns that matter in a real MS all qualify, so dask-ms
  reads no longer build one `RecordValue` per cell. getcolnp, casacure before
  → after (casacore): DATA 114 → 27 ms (45), FLAG 34 → 2.4 (3.0), WEIGHT
  20 → 1.1 (1.0), TIME 11.7 → 0.7 (0.7), ANTENNA1 385 → 1.0 (8.0).
- **IncrementalStMan range reads are linear.** Every row used to re-parse
  its bucket's whole interval index (two allocations sized to the bucket), so
  a column that changes every row (MS `ANTENNA1`) was quadratic per bucket.
  `IsmFile::for_each_cell_raw` parses each bucket's index once and walks it
  forward with the rows.
- **Tiled cell decode** uses a single `as_chunks` pass instead of a fallible
  reader call per element; `Table::getcol` resolves the storage manager once
  per call instead of per row (it cloned the SM type name per cell).
- **Tiled column flushes write only the pending cells, in place.**
  `patch_tsm_column` read the whole tile file, patched it in memory and
  rewrote it for every flush: O(column) I/O per dask-ms chunk. It now
  locates each pending cell with the reader's own geometry and row maps
  (`TsmFile::cell_location`, which also honours `cube.file_offset` and the
  TiledShapeStMan row map the old patch ignored), coalesces adjacent cells
  and writes just those byte ranges; Bool edge bytes are read-modify-written
  with mask clears instead of a per-bit loop.
- **StandardStMan in-place patch applies to real MS layouts.** It refused any
  DM holding an array/string column, even untouched, so FLAG_ROW (grouped
  with UVW in an MS) rebuilt the whole SSM file on every flush. Only the
  written columns must now be fixed-size scalars.
- **`putcol` bridge**: rows are sub-slices of the numpy buffer (the old
  `iter().skip(start)` re-walked from element 0 per row, quadratic in the
  chunk), the handle/store locks are taken once per `putcol` instead of per
  cell, and `putcell` no longer clones the column name per call.
  putcol+flush per 10k-row chunk over 100k rows, before → after (casacore):
  DATA 888 → 114 ms (37), FLAG 85 → 23 (3.5), FLAG_ROW 340 → 15 (5.1),
  WEIGHT 25 → 18 (0.9). The remaining write gap is the per-cell
  `RecordValue` buffering in `WritableTable`.
- **The write buffer holds only the rows written.** `WritableTable` kept one
  slot per TABLE row for every written column (`Vec<Option<RecordValue>>`
  plus a pending bitset); the first write after each flush re-allocated and
  initialised it and the flush freed it, so every chunk flush cost O(table
  rows) whatever the chunk size. Each column now buffers a row -> cell map
  of the written rows only, with a per-cell pending flag. Allocation per
  one-row putcell + flush on a 131k-row table: TSM 8.4 MB → 7.8 KB (no
  longer dependent on table size), SSM 8.5 MB → 90 KB (the rest is the
  bucket index re-read per flush); a one-row putcol + flush from Python on a
  100k-row table 0.35 → 0.058 ms. Trade-off: buffering a large chunk costs
  ~0.17 µs more per cell than a pre-sized slot (10k-row putcol ~20% slower on
  a 100k-row table, flush slightly faster, net about even there; the saving
  grows with the table size). Pinned by `tests/flush_cost.rs`.
- **An incremental flush parses `table.dat` once.** `flush()` parsed it for
  the preserving check, `flush_preserving` parsed it again, and each tiled
  column patch parsed it a third time for the endian flag; the parsed
  header is now passed down. The effect on these benchmarks is within
  noise (the file is small).

### Fixed

- **StandardStMan incremental flush wrote to the wrong column** when the
  written column was not the data manager's first-indexed column in table
  order: the SSM spec's `column_offset`/`col_index_map` were indexed by the
  table column index instead of the column's position within the DM
  (falling back to offset 0), overwriting another column's cells. Latent
  until the in-place patch was enabled for MS-like DMs; guarded by
  `ssm_patch_uses_within_dm_column_index`.
- **Zero-row `getcol`** returns an empty array of the column's dtype
  (casacore's behaviour) instead of `int32`.

- **Storage errors name the file they came from.**  `storage error: Permission
  denied (os error 13)` used to be the whole message, so a failure reaching a
  user through dask-ms (`ndarray_putcol` -> `table.flush()`) named neither the
  table nor the block at fault — while casacore names the file
  (`RegularFileIO: error in open or create of file <path>: <cause>`).  Every
  open in the storage managers now reports through `datafile::FileIoError`
  (`<path>: <cause>`), and the write path's own `table.dat` / `table.fN` reads
  and writes do the same, so the message reads

      storage error: /data/out.ms/table.f0: Permission denied (os error 13)

  The tiled storage manager's tile-file open also reports its real cause now:
  it was mapped to `MissingTileFile` whatever had gone wrong, so a permission
  error was reported as a missing file.  Reported as issue #12.

## [3.8.6] - 2026-09-24

### Benchmarks

- **`BENCHMARK.md` refreshed** from a full rerun of every benchmark on a new
  local machine (AMD Ryzen 5 5600G, 62 GB RAM, 2026-09-24). Highlights:
  casacure `putcol` is now at or below python-casacore per cell (37–38 vs
  50–53 ns/cell; 1.4× overall on the 20k bench), `getcol` is the remaining
  gap at ~2.7×, and full-column dask-ms chunked reads hold casacore parity
  (2.24 vs 2.23 GiB peak at `chunk = all`, ~180 MiB chunked; bounded reads at
  the ~160–200 MiB stack baseline). Test counts unchanged and green: 137
  passed / 1 skipped (Python), 151 lib + 15 integration + 6 python-crate
  (Rust), clippy/fmt clean.

## [3.8.5] - 2026-09-24

### Performance

- **A writable open no longer materialises the table** (`WritableTable`): the
  row count is now authoritative and a column's cell store is allocated only
  when that column is written, instead of `addrows` filling every row of every
  column with a clone of the column default. Opening the 429k-row, 25-column
  `bpcal.ms` for update — the first thing dask-ms's write-changed-only path
  does — cost **800.8 MiB before the first value was written**; it is now
  80.3 MiB, exactly python-casacore's 80.3 MiB. A read of an unwritten row
  answers with the column default (unchanged contract), and a flush writes it
  out. Flushed columns also release their buffers outright instead of blanking
  per-row slots. Measured on the skarabina changed-only flag workload
  (100k × [32,4] TSM MS, dask-ms per-chunk flush): the flag write went from
  2.09× casacore to **0.98×** at 2000-row chunks (266.7 → 125.7 MiB vs
  casacore 127.5 MiB) and 1.98× → 1.25× at 50 000-row chunks; the same
  end-to-end workload on `bpcal.ms` (VmHWM) fell from ~2.2 GiB to 0.86 GiB
  against casacore's 0.55 GiB. New regression test
  `tests/test_memory_chunking.py::test_writable_open_does_not_materialize_the_table`.

### Fixed

- **Writable-handle reads merge disk, pending writes and defaults.** A read on
  a write handle sent the whole row range to the on-disk snapshot, so rows
  added since the last flush (a freshly created table's `addrows`, or a column
  added this session) raised `row N not covered by any indexed bucket`.
  `getcol`/`getcell`/`getcellslice`/`getcolslice` now read the disk snapshot
  only for the rows it actually has (resolving the column by name+type, since
  `addcols`/`removecols` shift indices), take every other row from the cell
  store, and overlay the pending writes — matching python-casacore's
  `[0, 0]`-for-unset-rows behaviour (`test_check_putdata`, `test_tableascii`).
  An out-of-range row now raises `ValueError` before the storage manager is
  asked (casacore raises its own `RuntimeError: no such row`).
- **`drop_rows` renumbers the pending bitsets.** Row removal compacted the
  cell store in place but left each written-row bit at its old index, so a
  merged read answered with the pre-delete on-disk value
  (`test_taql_delete_insert_persist`: deleting row 1 of `[5, 2, 9]` read back
  `[5, 2]`). Regression test `drop_rows_renumbers_pending_bits`.
- **IncrementalStMan Bool cells are one byte.** ISM stores whole cells back to
  back (casacore writes `01 00 01` for three rows), not the StandardStMan
  bit-packed representation, but the bucket was sized with
  `scalar_cell_size(Bool) == 0`: three Bool cells stored no data at all and
  every read failed with `buffer too short: need 1 bytes at offset 0, have 0`
  (`test_scalar_roundtrip_incremental[boolean]`). Cross-checked byte-for-byte
  against python-casacore 3.8.1 in both directions. Regression test
  `ism_bool_column_stores_one_byte_per_cell`.
- **Subtable keyword paths keep the table-directory component.**
  `getkeyword`/`getkeywords`/`getcolkeywords`/`_getdesc` resolved a stored
  `Table:` link against the table's *parent* instead of the table directory
  (also used by dask-ms's keyword reads), so a relatively created MS reported
  `.../ANTENNA` where python-casacore reports `.../t.ms/ANTENNA`. They now use
  the core `resolve_subtable`, the same resolver as `getsubtables`.
  `test_relative_path_ms_links_resolve_from_any_cwd`.
- **Empty-shape array cells decode as empty.** An array-index record with
  `ndim == 0` — a variable-shape array column created with rows and not yet
  written — was decoded with `product()` over no dimensions, which is 1, so the
  reader claimed a single element and the last row's record ran past the end of
  `table.f0i` (`array reference 36 falls outside the array index file (len 40)`,
  hit by the dask-ms smoke's `WEIGHT` column and by a regrowth over such a
  table). Regression test `empty_variable_shape_array_cells_read_back_empty`.
- **A regrowth skips the disk for whole-column writes.** `materialize_all`
  reads the on-disk columns for rows that are not pending; when *every* row of a
  column was written in the session the buffer is the truth and the on-disk
  column (which may hold never-written array cells) is not consulted at all.
- **`test_memory_chunking` under a relative `PYTHONPATH`:** `_strip_shim`
  compared raw entries to the absolute `tests/shim`, so the CI-relative
  `PYTHONPATH=tests/shim` survived into the "real casacore" workers and every
  casacore measurement failed its backend assertion. Entries are now compared
  by `os.path.realpath`.
- **Stale test expectation corrected** (`test_getcell_keeps_singleton_dims`):
  a variable-shape `(1, 3)` cell was expected to be trimmed to `(3,)` on
  `getcell`; python-casacore 3.8.1 returns `(1, 3)` — commit 8a241a7 stopped
  the leading-singleton trim on purpose (trimming broke skarabina's CHAN_FREQ
  read) — so the test pins `(1, 3)`.
- **StandardStMan flushes are now incremental** (`patch_ssm_column`): a
  per-chunk dask-ms write no longer rebuilds the whole SSM column — only
  the buckets holding the written rows are patched in place (numeric and
  bit-packed Bool scalar cells; strings/records/arrays still rebuild). Peak
  RSS tracks the write chunk instead of the column: the skarabina
  write-changed-only FLAG+FLAG_ROW workload measured 273 MiB @ 2000-row
  chunks (was ~O(column) on every flush) vs 128 MiB for real casacore.
  Byte-identical to a full rebuild (regression test
  `ssm_incremental_flush_matches_full_rebuild`).
- **Partial writes after a full session no longer clobber untouched
  columns.** Two defects in the incremental-flush design: `touched` stayed
  sticky across flush/reopen (forcing a whole-table regrowth on every later
  flush), and the regrowth path default-filled every released cell instead
  of reading the on-disk value — so the dask-ms write-back smoke
  ("TIME clobbered") and a reopen-then-rewrite dropped whole columns to
  their defaults. `touched` now resets after each flush and
  `materialize_all` reads the disk for unreleased cells. Regression test
  `reopen_partial_write_preserves_untouched_columns`; the dask-ms smoke
  passes end to end.

## [3.8.4] - 2026-09-23

### Added

- **Memory-vs-dask-ms-chunking test suite** (`tests/test_memory_chunking.py`):
  measures peak RSS on both backends for dask-ms chunked reads and a
  skarabina-style write-changed-only FLAG patch, asserting memory tracks the
  dask-ms row chunk rather than the whole column (FLAG parity workload
  covered; see handover.md). Skips without dask-ms (CI), each backend only
  when importable; peak RSS is polled from the child's `/proc` VmHWM because
  sandboxed `getrusage`/`ru_maxrss` (inherited across fork+exec) are
  unreliable.

- **TiledShapeStMan: read and write** — the storage manager real casacore
  MSs use for DATA/FLAG/WEIGHT_SPECTRUM (tiling hypercubes across many
  rows; bpcal_mergA_tim_fast_ave.ms tiles 829 rows per bucket). casacure
  previously rejected it at open, so skarabina could not run its
  meerkat_imaging workload on the casacure backend at all.
  - The TSM header layout is shared with TiledColumnStMan up to the
    subclass payload: a shape-stman root carries no IPosition; after the
    cubes it closes with the default tile shape and the three row-interval
    maps (`Block`s of rowMap/cubeMap/posMap, where rowMap gives the LAST
    row of an interval and posMap its last cell position, cube 0 being
    casacore's placeholder for unset rows). `getcol`/`getcell` resolve rows
    through those maps, with interval-based position arithmetic, and rows
    outside every interval read as the column default (zeros), like
    casacore.
  - Writes emit the same layout: two interval entries covering all rows of
    a single real cube (casacore's `singleHypercube()` indexes a
    placeholder at `cubeSet[1]`, so a one-entry map over a one-cube file
    makes it read out of bounds — the segfault this fixes).
  - Byte-level interop verified in both directions: casacure reads
    casacore-written shape-stman tables, and casacore reads
    casacure-written ones bit-exactly (7x79x2 dcomplex round trip, plus
    the same via dask-ms `xds_from_ms` on a real MeerKAT MS).
  - SSM Bool columns are bit-packed too (one bit per row; casacore's
    FLAG_ROW on a real MS stores 429k rows in two 8 KiB buckets): the
    reader addresses cells in bits, the writer packs Bool scalar columns
    LSB-first, and the bucket layout keeps casacore's minimum bucket headroom
    so the index chain always fits. FLAG_ROW reads identical to casacore
    over 100k rows of the real MS.
  - Real-world details the fixtures had not covered: TSM Bool tiles are
    bit-packed (LSB-first, `Conversion::bitToBool`) — reads, writes and the
    reported bucket sizes follow that; a column whose storage-manager
    binding disagrees with its description (casacore MSs bind
    IncrementalStMan columns whose description says StandardStMan) resolves
    through the ColumnSet binding; and a column with no data cube at all
    (FLAG_CATEGORY in a fresh MS) opens without its tile file.
  - Column descriptions: TiledShapeStMan is now kept for fixed-shape
    array columns (a shape-less declaration, as skarabina's flag versions
    use, still stores via StandardStMan); `getdminfo()` reports the
    casacore SPEC (DEFAULTTILESHAPE, HYPERCUBES, IndexSize).

## [3.8.3] - 2026-09-21

### Fixed (found by the extensive core-tables test suite)

- **Int64 (`int64`) scalar columns can now be created.** The Python
  column-desc parser's `ValueType` table had no `Int64` entry, so a
  `valueType: 'int64'` desc was rejected (`bad valueType int64`) and int64
  columns were impossible through the `casacore.tables` surface even though
  the storage engine round-tripped them. `ValueType::Int64` is wired through
  case-insensitive `INT64` parsing, the table.dat name, the numpy/int64
  mapping, and the desc→`DataType` conversion; extreme ±2⁶³ values round-trip
  and persist across reopen.
- **`putcol` of `short`/`uint` numpy arrays silently wrote only the first
  row.** The scalar-coercion path was missing the `int16` and `uint32` arms,
  so those arrays fell through to a one-value fallback and rows 1+ stayed
  unset. The missing coercion arms are added (`int16`→short, `uint32`→uint).
- **`putcol` accepted wrong-typed and wrong-shaped writes.** A string (or
  other incompatible value) written into a double column was stored verbatim,
  and a fixed-shape array column accepted cells whose shape didn't match its
  declared shape — both silently corrupting column contents. `putcell` now
  validates the value's type against the column's element type and a
  fixed-shape array column against its declared cell shape before storing,
  raising `TypeError`/`ValueError` like python-casacore.
- **Unset cells now read as the column default.** New rows are given their
  column's default (casacore behaviour) instead of `None`, so a `putcol`
  shorter than the row count fills the given rows and the remainder read
  back as the default rather than erroring ("has not been set").
- **New coverage:** 4 core table unit tests (full dtype/boundary matrix with
  bit-exact NaN/−0.0/±inf and ±2⁶³, string length boundaries incl. UTF-8,
  empty/single-row tables, flush-then-reopen persistence) and a new
  `tests/test_core_tables_e2e.py` (59 end-to-end tests: every dtype through
  Standard/IncrementalStMan with reopen persistence, TiledColumnStMan and
  fixed/variable-shape arrays, slices/varcol, string boundaries, table and
  column keywords, table lifecycle, and the documented error paths).
- **dask-ms chunking is respected (memory-mapped data files).** A table open
  eagerly `fs::read` every data file (`table.f{seq}`, `table.f0i`, TSM
  tiles), so any read — even a dask-ms 1000-row chunk of a 1 GB column —
  materialised the whole file (~6 GiB RSS at every chunk size). The SSM/ISM/
  TSM data files are now `memmap2`-mapped (`datafile::Buffer`), so an open is
  O(1) memory and a chunked read touches only the requested rows' pages.
  Measured on the `scripts/bench_daskms_chunking.py` benchmark (1 GB MS via
  `xds_from_table`): peak RSS now scales with chunk size (4.2 GiB whole
  column → 1.1 GiB at 1000-row chunks, 3.7×), and a bounded read stays at
  the ~430 MiB Python/dask-ms baseline; previously it was ~6 GiB at every
  size. The casacore-vs-casacure memory footprint is compared in `MEMORY.md`
  and `BENCHMARK.md` (`scripts/bench_daskms_chunking.py`): both engines are
  bounded for chunked/windowed reads, and a full-column pass is now at
  casacore parity too (below).
- **Bounded streaming reads (full-pass memory floor removed).** A memory
  map alone left a full-column scan resident at ~1× the file (casacore
  streams through its bounded LRU storage-manager cache instead, ~0.14×).
  `Table::getcol` now drops the mapped data-file pages
  (`madvise(MADV_DONTNEED)`) for bulk reads (≥ 512 rows) once the cells are
  copied out, so a chunked full-column pass is resident at ~the working set:
  on the 977 MiB benchmark MS, peak RSS fell from ~1.1 GiB to **164 MiB**
  at a 1000-row chunk (casacore: 136 MiB) and to 425 MiB at 25 000 rows.
  Small/random reads (< 512 rows) keep the page cache. Mechanism and
  trade-offs are documented in `MEMORY.md`.
- **Typed-buffer `getcolnp` (read path matches casacore memory).** A read
  handle over a StandardStMan numeric column (scalar or fixed-shape array,
  incl. bit-packed bool) now decodes cells straight from the mapped data
  file into the caller's numpy buffer (`Table::getcol_raw` +
  `array_cell_region`/`scalar_cell_raw`, borrowed slices, with the mapped
  pages dropped as a long scan advances) — no per-cell `Vec<RecordValue>`/
  `ArrayData` intermediate. Measured on the 977 MiB benchmark MS: a single
  whole-column `getcolnp` (`chunk = all`) dropped 3.2 → 2.2 GiB, **at
  casacore parity** (2209 vs 2202 MiB), and all chunked sizes are at parity
  too (1163/327/164/164 vs 1163/331/165/136). Dask-ms reads via `getcolnp`,
  so real workloads now hold ~1 result buffer + a read window. Strings,
  records, ISM/TSM and variable-shape arrays keep the generic path. Added
  `test_getcolnp_array_matches_getcol` (typed path vs `getcol` across
  dtypes) as a regression test.
- **SSM array-cell decode is no longer per-element.** `read_array_cell`
  decoded every element through the `aipsio::Reader` (bounds checks per
  call, ~20 % of a chunked read's CPU). It now decodes the element region in
  a single `chunks_exact` pass with direct `from_{le,be}_bytes`; a
  250-chunk ranged scan of the 977 MiB column is 3.2× faster (2.4 s →
  0.75 s). Data files are mapped read-only and a handle stays a stable
  snapshot (a concurrent flush rewrites the file, so a stale handle sees its
  own captured state).

## [3.8.1] - 2026-09-19

### Versioning policy (from 3.8.2)

casacure versions against the casacore / python-casacore interface it mirrors.
The release number is **`<casacore-major>.<casacore-minor>.<casacure-patch>`**
(e.g. **3.8.2**): the first two digits are the casacore *interface* level
casacure implements (3.8 == the casacore 3.8.x / python-casacore 3.8.x table
surface), and the last digit is casacure's own patch counter — incremented by
one on every casacure fix / feature release and reset to 1 when the mirrored
interface moves (3.8 → 3.9 …). `casacure.__version__` reports the same
number. The crates.io `casacure` crate and the PyPI wheel share this one
three-part version, so every release publishes both together
(semver-valid `A.B.P` for Cargo and pip).

**Transition.** The four-part `3.8.1.<n>` scheme (first three digits ==
casacore's own number, fourth == casacure counter, crate pinned at `3.8.1`)
is retired after the `3.8.1.1` release. The casacure patch counter continues
into the last digit: the next release is **3.8.2**, then 3.8.3, …
(`3.8.2 > 3.8.1.1` under PEP 440, and it does not collide with the published
`3.8.1`). Historical changelog entries keep their real, published numbers.
PEP 440 floors like `casacure>=0.2.3` keep resolving (3.8.2 > 0.2.3).

All history from the 0.2.2 / 0.2.3 releases (helper surface, Path support,
array-column dtype fidelity, `getsubtables`/`copy`/`removecols`,
`DASK_MS_BACKEND=casacure` backend support, skarabina fixes) is carried
forward.

## [0.2.3] - 2026-09-19

### Added

- `Table.getsubtables()` — the subtable references from `Table:` keywords,
  resolved to absolute paths (matching python-casacore); a string keyword of
  the form `"Table: <path>"` is stored as a TpTable value (containers write
  subtable links exactly this way).
- `Table.copy(newtablename, deep=False, ...)` — on-disk table copy; `deep`
  also copies subtable directories (with a same-parent guard so a subtable is
  never copied onto itself).
- `Table.toascii(filename)` (0.2.2 work) plus `removecol(s)` — drop columns
  and their data from a writable table (accepts a single name or a sequence).
- `default_ms_subtable(name, path)` builds the standard subtable schema when
  no `tabdesc` is given (python-casacore behaviour); previously it created a
  zero-column table (unsupported).
- Descriptor builders and lifecycle helpers `makescacoldesc`, `makearrcoldesc`,
  `makecoldesc`, `maketabdesc`, `makedminfo`, `tableexists`, `tabledelete`,
  `tablecopy` (0.2.2 work) — the python-casacore `casacore.tables` helper
  surface that dependent packages import.
- `DASK_MS_BACKEND=casacure` support (tmolteno/dask-ms fork) makes dask-ms run
  on casacure with no casacore shim; skarabina (352/355 tests) runs
  end-to-end on casacure.

### Fixed

- Array-column `putcol`/`putvarcol` with Python list/tuple values (0.2.2),
  and 1-element array cells now stay `RecordValue::Array` (an ncorr=1 CORR_TYPE
  writes `[[9]]` instead of a scalar the storage managers reject).
- numpy `<U`/`<S` string ndarrays now store into scalar and array string
  columns (dask-ms writes subtable strings this way).
- `getcell` keeps `(1,1)` cells 2-D — an nchan=1/ncorr=1 MS's FLAG/DATA cells
  no longer read back as 1-D, so dask-ms's exemplar inference matches the
  descriptor.
- Columns declared `TiledShapeStMan`/`TiledCellStMan`/`TSM*Bounded*` are
  created with StandardStMan (no variable-shape tiled manager; values
  round-trip, only the on-disk layout differs) — skarabina's flag-version
  tables.
- `ci.yml` runs the ported/type suites against casacure via the in-repo
  `tests/shim` (they assert casacure's strict unset-cell contract).
- scalar dtype coercion for list/tuple/pure-Python-complex puts (0.2.2);
  `getcol` dtype fidelity incl. uchar→uint16 promotion and complex ndarrays
  (0.2.2); `ORDER BY` spaced form (0.2.2); Path support (0.2.2).

## [0.2.2] - 2026-09-19

### Added

- **`tests/test_casacore_ported.py`**: 9 tests ported from python-casacore's
  `tests/test_table.py` (`test_check_datatypes`, `test_check_putdata`,
  `test_addcolumns`, `test_keywords`, `test_subset`, `test_subtables`,
  `test_tableascii`, `test_complete_desc`, `test_required_desc`) with the
  python-casacore builder helpers (`makescacoldesc`, `makearrcoldesc`,
  `maketabdesc`, `makecoldesc`, `makedminfo`) inlined. Tests run through the
  `casacore` shim; porting them surfaced and fixed the real gaps below.
- **`Table.toascii(filename, columnnames=None)`** — writes the
  `tablefromascii`-compatible ascii format (whitespace-separated name/type
  lines, one data row per line).
- **`DIFFERENCES.md`** — documents deliberate behavioural contracts where
  casacure diverges from casacore/python-casacore (unset cells raise instead
  of reading the type default), and why.

### Fixed

- **Scalar `putcol`/`putcell` element types**: Python lists/tuples (and pure
  python complex values) now cast each element to the column's declared type,
  matching casacore — `uchar`/`short`/`uint`/`float`/`complex` columns no
  longer store value as int/int/double/… (`cast_scalar_to` in convert.rs;
  `value_to_cells` in table.rs).
- **`getcol` dtype fidelity**: `scalars_cells_to_array` now covers
  Short/UShort/UInt/Complex/DComplex cells and promotes `uchar` columns to
  `uint16` on read (python-casacore quirk), so casacure-crafted tables round-
  trip at the declared precision.
- **`os.PathLike` in constructors**: `table()`, `default_ms()`,
  `default_ms_subtable()`, `tablefromascii()` accept `pathlib.Path` via a
  shared `__fspath__` coercion (python-casacore's `test_path_support`).
- **`complete_ms_desc("MAIN")` / `required_ms_desc("MAIN")`** now alias the
  main MS (schema key `"MS"`), matching python-casacore.
- **Empty `dataManagerType`/`dataManagerGroup`** in a column descriptor now
  means `StandardStMan` (python-casacore's `makescacoldesc(x, val)` writes
  `''`), instead of failing with "unsupported data-manager type".
- **`putkeyword`/`putcolkeyword` accept a table object** — stored as a
  `TpTable` reference (like python-casacore) and read back as `Table: <path>`.
- **`pyobject_to_record` handles `PyComplex`** for complex keyword/cell
  values instead of stringifying them.
- **TaQL accepts `ORDER BY <expr>`** (casacore's spaced form) as an alias of
  `ORDERBY` — the ported `test_subset` uses the real syntax; covered by a new
  Rust parser test (`order_by_spaced_form_matches_orderby`).

## [0.2.1] - 2026-09-19

### Added

- `casacure-test` / `casacure-bench` console scripts (wheel entry points,
  run outside pytest), and the scalar-column dtype-coercion fix they surfaced
  (see the Unreleased section).

## [3.8.1.1] - 2026-09-20

### Fixed

- **`numpy` is now a declared runtime dependency** (`dependencies = ["numpy"]`
  in `pyproject.toml`). The `getcol`/`putcol`/`getvarcol` surface returns and
  accepts the same numpy-typed values as python-casacore (which also
  hard-depends on numpy), and the `casacure-test` / `casacure-bench` scripts
  build numpy vectors — but the package shipped with `dependencies = []`, so
  a bare `pip install casacure` gave a package that panicked
  (`PanicException`) on the first `getcol`, and `casacure-test` crashed with
  `ModuleNotFoundError`, whenever numpy was not already installed. numpy is
  now pulled automatically; the C++ casacore library remains absent.
- **TaQL WHERE / GROUPBY evaluation is no longer O(n²)**: `EvalCtx::column`
  cached a column as a `Vec<TqValue>` but returned a *full clone of the whole
  column* on every cache hit, so a `WHERE` that read one column once per row
  cloned the entire column per row. A `WHERE` scan over 20 000 rows that
  read one column was a ~400M-element clone storm: `SELECT * WHERE TIME > …` measured 8.6 s, now
  ~50 ms (~170×); with ORDERBY 13.8 s → ~56 ms (~245×); GROUPBY+`g*`
  aggregates share the same accessor. `column()` now returns a `Ref` into the
  cached column and the column is materialised once (the previous insert
  cloned it a second time).
- **`casacure-bench` no longer aborts when real python-casacore is installed
  alongside**: the casacore comparison leg deleted its table directory while
  the table object was still open. On drop, python-casacore's `PlainTable`
  destructor releases the table lock, whose callback re-opens
  `table.dat_tmp`; with the directory gone that threw `AipsError` from a
  destructor → `std::terminate` (SIGABRT). Each leg now closes its table
  before removing the directory, so the benchmark runs to completion and
  prints the casacure/casacore ratio instead of core-dumping.
- **Write ops are buffered instead of rewriting the whole table per call**:
  `putcol`, `putcell`, `putvarcol`, `putcolslice`, `addrows`, `removecols`
  and the keyword setters now mark the shared in-memory cell store dirty and
  return; the physical rewrite (`table.dat` + every data file) happens only
  when the on-disk state is actually needed — explicit `flush()`/`close()`/
  context exit, a mutating taql statement, `query()`/`sort()`, or
  `getdminfo()`. Matches python-casacore's buffered storage-manager
  behaviour. Measured on the 20 000-row benchmark: `casacure-bench` putcol
  4.33 → 1.65 ms (7.2× → 2.3× vs real casacore), ~145 → ~60 ns/cell in the
  scaling micro-benchmark; repeated `flush()` on a clean store is a no-op.

### Added

- **`casacure-test` and `casacure-bench` console scripts** (wheel entry
  points `casacure:run_tests` / `casacure:run_benchmark`, implemented in the
  extension so they run from the installed wheel):
  - `casacure-test`: 14 self-tests over the public `casacure.tables` API —
    scalar/array/string round-trips, fixed-shape arrays, dcomplex/int16 dtype
    coercion, variable-array putvarcol/getvarcol, record columns, taql SELECT,
    `table.query()/sort()` (the DDFacet/killMS pattern), getkeyword,
    default_ms subtables + TpTable keyword, multidim strings, addrows
    persistence. Prints a per-check summary; exit code = number of failures.
  - `casacure-bench`: times putcol / getcol / taql WHERE+ORDERBY on an n-row
    table, and compares against real python-casacore when it is importable as
    a distinct module (the `casacore` shim and a missing casacore are both
    detected and reported as casacure-only).
- **Fixed a real bug the self-test exposed**: `putcol` of int64/int16 (and any
  non-column-dtype) numpy arrays into *scalar* columns silently wrote zeros —
  dtype coercion now applies to scalar columns too (it already covered array
  columns). Verified int32/int64/int16 all round-trip.

### Added

- Table selection API driven by DDFacet's casacore usage (DDFacet's MS data
  path uses only `casacore.tables`: `getcol`/`putcol`/`addcols`/
  `getcoldesc`/`colnames`/`nrows`/`getkeyword`/`query`/`sort`/`getcolslice`):
  - `table.query(taql)` — rows matching a TaQL selection expression, as a
    new table (DDFacet: `t.query("FIELD_ID==1")`);
  - `table.sort(column)` — table sorted ascending by a column (DDFacet:
    `t.query(...).sort("TIME")` in `ClassMS.GiveMainTable`);
  - `table.select(taql)` — alias of `query` (casacore returns a
    TableIterator; a filtered table suffices for DDFacet);
  - `table.getkeyword(name)` — single keyword value (None when absent).
  DDFacet's `pyrap.images.image` imports are astropy-backed (the `image`
  module is only used via `image(...).getdata()` in a few test/mask paths and
  `KeepCasa` is unimplemented), so no CASA-image subsystem is required; the
  `pyrap.measures`/`quanta` usage appears only in the montblanc/utilities
  paths (`GiveDate`), tracked as optional future work.

### Fixed

- **int64 `TiledColumnStMan` columns written by casacure were unreadable by
  casacore** (two defects of the same class; surfaced by the new `tsm` write
  round-trip tests and confirmed by a casacure-write → casacore-read interop
  check):
  1. the TSM header's per-column type map omitted `Int64`, falling through
     to `TpTable` (12) instead of `TpInt64` (29) — wrong header metadata and
     a casacore "mismatch in data type" rejection;
  2. the `table.dat` column-descriptor class name used the lowercase type id
     `int64   ` in `ArrayColumnDesc<int64   `, but casacore's ColumnDesc
     registry (`ColumnDesc.cc` `initRegisterMap`) keys on the exact spelling
     and writes `Int64   ` — casacore aborted in `ColumnDesc::getFile` on
     open; every other type id already matched.
  Both fixed (`casaure_dtype_code: Int64 => 29`;
  `tabledesc::data_type_id: Int64 => "Int64"`) and pinned by unit tests; a
  casacure-written int64 TSM table now opens in python-casacore with exact
  values.

### Added

- **Unit-test expansion**: +28 tests, from 71 to 99.
  - `tsm` (was 0): `write_tsm_file`/`parse_header`/`read_cell` round-trip
    for every tiled element type in both byte orders, one-byte-per-element
    Bool tiles, multi-tile row spill (tile-offset math), and the
    row-out-of-range / unsupported-type / tile-too-small / bad-root error
    paths.
  - `tabledesc` (was 0): binary `write_table_desc`/`parse_table_desc`
    round-trip across scalar/array/record columns, `from_desc_json`
    (scalar+array+record kinds, CASA shape reversal, keyword capture,
    data-manager normalization), every `data_type_id` spelling pinned to the
    casacore on-disk form, and parse-error paths.
  - `ms_schema` (was 0): all 36 vendored descriptor entries parse, the
    MS + 17-subtable coverage and complete/required pairing, required ⊆
    complete MS, and the `MS_VERSION` keyword / fixed-shape spot checks.
  - `ism` (was 2): `write_ism_file` round-trips (both endians, interval
    compression, multi-bucket boundary), and the `write_ism_blob` spec.
  - `record` (was 5): scalar write/read round-trip for every scalar type in
    both byte orders, and a nested table-record write/read round-trip.

- **TaQL function library (Tier A)**: the expression evaluator grew from 7
  scalar functions to a real casacore-style library in `taql.rs` —
  numeric/trig/constants (`pi e c abs sign square cube floor ceil round int
  sqrt cbrt exp ln log log10 sin cos tan asin acos atan atan2 sinh cosh tanh
  pow fmod`), complex parts (`complex real imag ampl arg phase conj norm`),
  strings (`len upcase downcase capitalize reversestring trim/l/rtrim substr
  replace str`), presence/predicates (`isnan isinf isfinite isdefined isnull
  iscolumn iskeyword`), arrays (`array shape ndim nelements transpose
  reversearray flatten`), and the plain statistic families over scalars and
  array cells (`min max sum product sumsqr mean variance samplevariance
  stddev samplestddev avdev rms median fractile any all ntrue nfalse`) with
  int-preserving typing. Group context gained the typed `g*` aggregates
  (`gmin gmax gsum gsumsqr gproduct gmean gavg gvariance gstddev grms gmedian
  gfractile gfirst glast gany gall gntrue gnfalse`), and nested group
  functions now work (`nelements(gaggr(col))`). Row aliases `rowid`/
  `rownumber`/`rownr` and `iif` too.
- **TaQL `LIKE` / `ILIKE` / `NOT LIKE` and `IN`**: SQL `%`/`_` pattern
  matching with `\` escapes (case-insensitive for `ILIKE`), and the `IN`
  / `NOT IN` set operator over `(...)` and `[...]` literal sets (empty sets
  match nothing); both at comparison precedence with `NOT` handling.
  Date/time functions and the `s`/`running`/`boxed` statistic variants remain
  TODO (§5).
- **TaQL `HAVING`, `OFFSET`, `COUNT` and grouped `ORDERBY`**: the GROUPBY
  pipeline now supports a post-group `HAVING` filter (with aggregate
  expressions such as `HAVING GCOUNT() > 1`, which required enabling binary
  expressions in group context with the full group visible), `ORDERBY`/`DESC`
  on grouped output (via a group-context `sort_groups`), and `OFFSET` in
  `LIMIT n OFFSET m` (row and group modes). The standalone `COUNT [col|*]
  FROM table [WHERE expr]` command returns a one-row count table.
- **TaQL date/time functions**: the MJD calendar family with casacore MVTime
  semantics (`mjd`, `mjdtodate`, `datetime` (ISO string parse), `date`,
  `time` (fraction-of-day as radians), `year`, `month`, `day`, `week`
  (year-week), `weekday`/`dow` (1=Mon..7=Sun), `cmonth`, `cdow`/`cweekday`,
  `cdate` (`DD-Mon-YYYY`), `ctime`, `cdatetime`/`ctod`) — numeric output
  verified against real casacore 3.8.1 for anchors (2000-01-01 = MJD 51544,
  1858-11-17 = 0, 1970-01-01 weekdays/week values).
- **TaQL plural statistic variants**: `sums`/`products`/`sumsqrs`/`mins`/
  `maxs`/`means`/`avgs`/`variances`/`samplevariances`/`stddevs`/
  `samplestddevs`/`avdevs`/`rmss`/`medians`/`fractiles`/`anys`/`alls`/
  `ntrues`/`nfalses` apply the aggregate element-wise across equal-length
  arrays (scalars broadcast; mismatched lengths error).
- **TaQL write statements (Tier B)**: `UPDATE table SET col = expr [WHERE]
  [ORDERBY] [LIMIT] [OFFSET]` (expression results are coerced to the column
  type, so `WHAT * 10` into an `Int` column writes 200, not 0), `DELETE FROM
  table [WHERE ...]`, `INSERT INTO table [(cols)] SELECT ...`, `SELECT ...
  INTO table FROM ...` (result column types inferred from the values),`
  DROPTABLE table`, `ALTER TABLE` (ADD / DROP / RENAME COLUMN, SET / REMOVE
  keyword), `SHOW TABLE` / `SHOW` / `HELP`, and `CALC expr FROM table`.
  In-place edits follow the existing materialise → mutate → `WritableTable`
  → `flush()` path the pyo3 layer already uses; `create_table` now removes
  stale data files so an in-place regeneration cannot leave orphaned columns
  or renumbered managers behind (subtable dirs and `table.info`/`lock` are
  preserved). Paths may be quoted (`'...'`) to avoid keyword collisions.
- **TaQL `~`/`!~` pattern operator and `hms`/`dms`/`hdms`, running/boxed**:
  completes the scalar-function set. `regex('p')` / `pattern('p')` /
  `sqlpattern('p')` build pattern values matched against a string with the
  `~` / `!~` comparison operator (a plain string RHS is a bare regex); a
  small internal backtracking regex engine covers literals, `.`, `^`/`$`,
  `*`/`+`/`?`, `[...]`/`[^...]`, `(...)` and `a|b` — no new dependency.
  `running*`/`boxed*` return the cumulative (prefix) statistic over an array
  (`runningsum`, `boxedmean`, ...). `hms`/`dms`/`hdms` format radians as
  sexagesimal strings (`06h00m00.000`, `+090d00m00.000`), matching casacore
  for the anchored values.
- **TaQL statements exposed through the pyo3 `taql` / `table.taql()` surface**:
  the module-level `taql()` previously accepted only `SELECT`/`CREATE`; it now
  dispatches every statement the core implements — `UPDATE`, `DELETE`,
  `INSERT INTO`, `ALTER TABLE`, `DROPTABLE`, `SHOW TABLE`/`SHOW`/`HELP`,
  `CALC`, and `COUNT` — and returns the statement's result table (an empty
  table for UPDATE/DELETE/INSERT/DROPTABLE, the column listing for SHOW,
  the evaluated expressions for CALC, the count row for COUNT). Statement
  references work both as `$N` tables (passed in the `tables=[...]` list or
  via `table.taql()`) and as on-disk paths, quoted or bare.
- **Fixed stale reads / clobbering after a mutating TaQL statement**: a
  writable `table` handle opened before (or reopened after) a statement that
  rewrote the table kept a stale in-memory snapshot — reads showed the
  pre-statement values, and `close()` regenerated from the old cells,
  silently reverting the change on disk. `execute_into` now reports every
  directory a mutating statement writes, and the pyo3 layer re-materialises
  the shared writable backing for those directories, so live handles and the
  next open read the fresh files. (A `DROPTABLE`d directory drops its cached
  entry.)
- **Fixed `INSERT INTO` typing**: result values are coerced to the target
  column type like `UPDATE` (an `Int64` SELECT expression `INTO` an `Int`
  column previously stored 0 — now 105 lands as 105).
- **Uniform table references**: `SELECT ... FROM` and `COUNT ... FROM`
  accept the same forms as the statements — quoted `'path'`, `$N`, and
  unquoted (relative or absolute) paths — by routing through the shared
  table-reference parser (`#test_taql_*` / `#test_table_taql_*` regression
  suite in `tests/test_casacore_helpers.py` pins all of the above).

### Added

- **`casacure.quanta` — the casacore units/quantity subsystem ported**:
  `Quantity` (value + unit), the `Unit` parser (SI base dimensions, the
  radio-astronomy unit set — Jy/deg/arcsec/pc/Hz and friends — SI prefixes,
  product/quotient/exponent unit strings), SI conversion and the canonical
  form, the arithmetic operators (`+ - * / pow root sqrt` with casacore's
  display strings `"1500 km.m"`/`"0.006 km/(m)"`/`"9 (km)2"`), `get_value`
  conversion, in-place `convert`, `to_unix_time`, `near`/`nearabs`,
  `constants`/`units`/`prefixes` metadata tables, and the time/angle value
  classes (MJD ↔ Gregorian calendar, `HH:MM:SS` and `+DDD.MM.SS`
  sexagesimal display). The `%g` number formatter and str/repr split match
  python-casacore exactly; the whole surface is **verified byte-for-byte
  against real `casacore.quanta` 3.8.1** (live parity test in
  `tests/test_quanta.py`, 11 tests). The calendar/sexagesimal primitives
  were extracted from the TaQL date/`hms`* functions into
  `crates/casacure/src/quanta.rs` (shared, not duplicated); the full
  `casacore.measures` M* transforms remain out of scope.

### Fixed

- **Hot-path borrows: two avoidable copies removed** (profiled; no
  behaviour change).
  1. **`putcol` array write no longer boxes every element twice**:
     `value_to_cells` built one heap `RecordValue` per array element and then
     re-iterated that list to build the typed `ArrayData` (discarding the
     per-element boxes). `ndarray_cells_typed` now builds each row's typed
     `Vec<T>` directly from the (borrowed, read-only) numpy view in one
     pass — no intermediate `RecordValue` per element.
  2. **Read-only table handles hold the opened core table** instead of
     re-opening (re-reading `table.dat` and every storage-manager file) on
     every data call. Each `getcol`/`getcolnp`/`getcolslice`/`getcell` used
     to re-read the *entire* table; a 325 MB table now reads a 100k-row
     slice at the per-cell floor (~8 ms/call) instead of re-reading 325 MB
     per call. The pyo3 `taql` wrapper borrows the held tables directly
     (`Inner::Read(Arc<Table>)`). A read handle is now a snapshot: reopen
     to see out-of-band `taql` mutations.

## [0.2.0] - 2026-09-19

### Changed

- Version bump 0.1.0 -> 0.2.0 (workspace package + workspace dependency, in
  lockstep); the release is tagged `v0.2.0` to drive CI and the crates.io /
  PyPI trusted-publishing workflows.
- `crates/casacure` README shipped in the crate (description, features, Rust
  usage examples, author: Tim Molteno <tim@elec.ac.nz>); `readme`, `authors`
  and `keywords` metadata added to the crate manifest; pyproject author email
  corrected to tim@elec.ac.nz.
- Top-level README retitled "casacure and python-casacure", framing the two
  user-facing packages (the `casacure` Rust crate and the python-casacure
  PyPI package, module `casacure.tables`); the internal `casacure-python`
  crate is noted as build-only, not published to crates.io.
- Publishing setup: PyPI via GitHub trusted publishing (OIDC,
  `publish-python.yml`), crates.io via trusted publishing
  (`rust-lang/crates-io-auth-action`, `publish-rust.yml`, no API token);
  `casacure-python` marked `publish = false` so the crates.io package is the
  `casacure` crate.
- Python 3.14 support: pyo3 0.27 / numpy 0.27; `requires-python >=3.9,<3.15`;
  macOS/Windows publish wheels for CPython 3.10-3.14 (Linux manylinux covers
  3.9-3.14).
- Python package metadata completed for PyPI (PEP 639 SPDX license,
  authors, keywords, classifiers, project.urls, sdist hygiene via
  MANIFEST.in).


### Added

- Project scaffolding: Cargo workspace with the `casacure` core crate
  (`crates/casacure`) and `casacure-python` pyo3 bindings crate
  (`crates/casacure-python`), pip-installable via maturin (`pyproject.toml`).
- casacore as a git submodule (shallow clone of casacore master, commit
  `56a917a`) for reference and compatibility testing.
- `types` module: `ValueType` enum covering all 11 CASA types with every
  python-casacore alias, canonical/`table.dat` names, numpy dtype mapping, and
  element sizes — 7 unit tests.
- Python bindings: `casacure.numpy_dtype()` / `casacure.casa_type()` type
  mapping functions.
- Comparison test framework (`tests/test_types_compat.py`): creates real CASA
  tables via python-casacore TaQL DDL and verifies casacure's type mapping
  against actual descriptor and `getcol` behaviour — 5 tests. Documented
  casacore quirks: no TaQL `USHORT`, `uchar`→`uint16` promotion in `getcol`,
  `getcolnp` unsupported for uchar/short/uint, 1-D strings as Python lists,
  TaQL boolean code `B`.
- `TODO.md` subtask tracker and `ARE_WE_CURED.md` progress document.
- Rust-side comparison tests (`crates/casacure/tests/compat_fixtures.rs`):
  `tests/make_fixtures.py` writes real casacore tables plus `manifest.json`
  into `tests/fixtures/` (gitignored), and manifest-driven
  `cargo test -p casacure` integration tests verify `ValueType` parsing and
  the observed `getcol` dtypes (including the uchar→uint16 promotion quirk)
  without needing the pyo3 bindings — 3 tests.
- GitHub issues #1–#7 for each major functionality area (§1 on-disk format,
  §2 lifecycle/locking, §3 column access, §5 metadata, §6 TaQL, §7 MS schema,
  dask-ms integration).
- CI: GitHub Actions workflow (`.github/workflows/ci.yml`) — generates the
  casacore fixtures, runs `cargo test --workspace`, `cargo fmt --check`,
  `cargo clippy -D warnings`, builds the bindings with `pip install .`, and
  runs the pytest comparison suite.
- `aipsio` module: cursor-based reader for casacore's canonical AipsIO byte
  format — magic check, u32/u64, length-prefixed strings, and typed object
  headers (root vs nested), now endian-aware (`new_le` for the StandardStMan
  data files) — 5 unit tests.
- `ssm` module: StandardStMan data-file (`table.f0`) reader — the
  `"StandardStMan"` header (bucket size, bucket/index locations, endian flag
  with mismatch validation), the index assembled from the chained index
  buckets, `SSMIndex` decoding (used buckets via `lastRow`/`bucketNumber`
  blocks, v1 uInt / v2 u64 rows, `SimpleOrderedMap` free-space), and scalar
  cell reads for every numeric type, bit-packed Bool, fixed-length strings,
  and inline short (≤8 char) variable strings — the bin-bucket
  (SSMStringHandler) path for longer strings is a known gap. `parse` takes
  the table's data-file endianness; `read_scalar_cell` ties the spec offsets
  from `table.dat` to bucket cells. 10 unit tests incl. rows spanning
  multiple data buckets and an index spread over a bucket chain; fixture
  test verifies all 10 values of the casacore-written `typed.tab` read back
  exactly (bool, uchar, int16/int32/uint32, float, double, complex,
  dcomplex, inline "hello" string) from its little-endian `table.f0`.
- Writing: `aipsio::Writer` serializes canonical AipsIO (big or little
  endian) with length-patched framed objects; `record.rs` gained
  `write_scalar_value` and `write_table_record` (empty + scalar/string
  nested records), `tabledesc.rs` `write_table_desc`/`write_column_desc`
  (scalar + array class names verified byte-exact against the casacore
  fixture), `columnset.rs` `write_column_set` + `write_standard_stman`
  (SSM spec blob), and `ssm.rs` the full data-file writer
  (`write_standard_stman_file`: header, data buckets, SSMIndex stream,
  index-bucket chain) with `encode_scalar_cell`.
- `create_table(path, desc, values)` writes a complete scalar-column table
  (`table.dat` + `table.f0`), packing columns into a bucket tile whose
  offsets match casacore's `getFree`/`addColumn` best-fit layout exactly
  (unit test reproduces the real fixture's offsets
  `[0,4,36,100,228,356,484,740,996,1508]` and bucket size 1892).
- `examples/create_sample_table.rs` writes a sample table for interop
  checks. Byte-level write-interop proven: python-casacore reads the
  casacure-written table — 3 rows (int/float/string) and 100 rows spanning
  multiple buckets — returning exactly the written values.
- 11 new writer unit tests (layout vs fixture, table.dat round-trip,
  create→read-back of all 10 typed values, multi-bucket row distribution,
  long-string rejection).
- Fixed-shape array columns (StandardStMan): the array sub-format is now
  read **and** written. Bucket cells hold an `Int64` byte reference into
  `table.f0i` (StManArrayFile / StManAipsIO): files start with
  `[u32 version][1-byte length]` and hold one record per row of
  `[ndim][CASA-order dims][element data]` — dims are reversed relative to
  the logical row-major shape (discovered from the casacore fixture: a 2x3
  complex array stores `[3,2]`). `ColumnSet` array bindings carry the same
  CASA-order `IPosition` shape (`columnset::parse_column_set` previously
  misread this as a string). Element types: all numerics + bit-packed Bool
  arrays; string arrays not yet.
- `read_array_cell` / `encode_array_record` + `create_table` array-column
  support (bucket region = 8-byte refs, fanning out to `table.f0i`).
- `tests/make_fixtures.py` gains an `array.tab` fixture (2x3 complex `ARR`
  + scalar `IDX`, 2 rows). Fixture test verifies the real casacore
  `array.tab` array/index layout (offsets `[0,256]`, CASA shape, complex
  values, the `StManArrayFile` double-index-bucket copy at offset 8 vs 196).
- Array write-interop proven: python-casacore reads casacure-written
  fixed-shape array columns exactly (`getcoldesc` option 4, logical shape
  `[2,3]`, all values; 3 rows and 100 rows across multiple buckets).
- `examples/create_sample_table.rs` now writes an array column too.
- SSM string buckets (`SSMStringHandler`): variable strings longer than 8
  chars are read **and** written. The string bucket has a 16-byte
  **big-endian canonical** header `[unused][usedLength][nDeleted][nextBucket]`
  (independent of the data-file endianness) with raw string data from byte
  16; strings spanning buckets chain via `nextBucket`. New `longstr.tab`
  fixture (52/65-char strings, 2 rows) verifies the real casacore layout
  (bucket 2, refs `[2,0,52]`/`[2,52,65]`, used=117/nDeleted=379), and
  `read_scalar_cell` now resolves long-string cells through the buckets
  instead of erroring. `create_table` grows string buckets (a
  `StringBuckets` writer mirroring `putData`, incl. roll-over chaining) and
  writes them after the index buckets with `last_string_bucket` set.
- Long-string interop proven: python-casacore reads casacure-written strings
  exactly (3-row sample labels, plus 1000-char strings chained across
  multiple string buckets).
- IncrementalStMan support (the MS index-columns storage manager): the
  `table.f0` reader decodes the `"IncrementalStMan"` header (v4/v5, bucket
  size / counts), the `ISMIndex` at the end of the file (bucket boundaries +
  bucket numbers), and the per-bucket interval index
  (`[u32 indexOffset][data][per-col: nr, rownrs, offsets]`) — repeated
  values across consecutive rows share one stored value (incremental
  compression, verified: `[0,0,1,1,1,2]` stored as intervals
  `[0..1],[2..4],[5..5]`). The `option 1`/Direct descriptor flag is a schema
  hint — the layout doesn't depend on it. New `ism.tab` fixture (TIME double
  + ANT1 int in ISM, VAL float in a second StandardStMan DM) verifies
  multi-data-manager tables where `table.f0` is ISM and `table.f1` is SSM.
- `create_table` now supports **multiple data managers** in one table: data
  managers are grouped by type in column order, given sequence numbers, and
  each gets its own `table.f{seq}` file (IncrementalStMan
  `write_ism_file` with interval compression, StandardStMan as before plus
  `table.f{seq}i` for arrays). The ColumnSet writer is generalized to a
  multi-DM form (`write_multi_column_set`, `DmBlob`). Full-MS-pattern
  interop proven: python-casacore reads a casacure-written table combining
  SSM scalars, long strings, fixed-shape arrays, **and** ISM TIME/ANT1 —
  4 files, all values exact.
- TiledColumnStMan support (the MS visibility-data storage manager): the
  `table.f{seq}` reader parses the canonical big-endian `"TiledColumnStMan"`
  header (fixed cell shape), the nested `"TiledStMan"` object (row count,
  column types, hypercolumn name, tile files, hypercubes), and each
  hypercube's `cubeShape`/`tileShape`/file offset. The tile data file
  (`table.f{seq}_TSM{fileSeqNr}`) is a bucket file: tile `t` at
  `fileOffset + t*bucketSize`, and a row's fixed-shape cell spans the full
  non-row tile dims (verified against the real casacore `tsm.tab`: cell
  `[3,2]` dcomplex, tile `[3,2,5461]`, bucket 524256 bytes).
- `write_tsm_file` + `create_table` support for TiledColumnStMan columns
  (one fixed-shape array column per group; the DM ColumnSet blob is empty —
  the spec lives in the header file, which carries the DM sequence number
  that casacore validates on open).
- **Bug fix**: the SSM index-bucket `[checkNr][nextBucket]` header is written
  in **big-endian canonical** regardless of the data-file endianness; both
  the reader and writer now do so (the reader previously followed
  little-endian next-pointers, breaking chained indexes in little-endian
  tables — caught by the `tsm.tab` fixture where the index spills across a
  chain into a reused free bucket).
- Full-MS-pattern interop proven: python-casacore reads a casacure-written
  table combining StandardStMan scalars + long strings + `table.f0i` arrays,
  IncrementalStMan TIME/ANT1, and TiledColumnStMan DATA — 6 files, every
  value exact.
- Data-manager info (`getdminfo`) round-trip: `get_dminfo` builds the
  exact python-casacore `table.getdminfo()` dictionary — `*N` records with
  TYPE/NAME/SEQNR/SPEC/COLUMNS (sorted columns) — with per-manager SPECs
  read from the data-file headers: StandardStMan
  (MaxCacheSize/BUCKETSIZE/PERSCACHESIZE/IndexLength), IncrementalStMan
  (MaxCacheSize/BUCKETSIZE/PERSCACHESIZE), and TiledColumnStMan
  (incl. the HYPERCUBES CubeShape/TileShape/CellShape/BucketSize records).
  Verified byte-for-byte against casacore on the typed/ism/tsm fixtures.
- `create_table` now groups columns by (data-manager type, group) and names
  managers by their group (the `_N` auto-suffix applies to `addcols`,
  tracked for the future column-management step); SSM/ISM/TSM spec names
  follow the group. Full multi-DM interop re-verified (SSM + ISM + TSM in
  one table, all values exact; dminfo NAME now e.g. `TiledData_GROUP`).
- Table lifecycle (§2): a `Table` object tied to a table directory with
  `open(dir, readonly)` / `create(dir, desc, values)`, advisory
  `lock`/`unlock` (internally no-op — no OS locks are held, as the crate
  never needs them), `flush`/`close`, `is_writable()`, `name()`, plus
  `nrows()` and `colnames()`. All content is owned, so a `Table` is
  `Send + Sync` and safe across threads; opening eagerly loads every data
  manager (SSM/ISM/TSM files by sequence number) so later column reads have
  the files ready. `lockoptions="user"` semantics are covered by the
  advisory lock.
- Column data access — the §3 read hot path: `Table` gains `getcell(col,
  row)`, `getcol(col, startrow, nrow)`, `getcolslice(col, blc, trc,
  startrow, nrow)`, `getcellslice(col, row, blc, trc)`, and `getvarcol(col)`
  (all rows). Cells dispatch by data manager (SSM scalar/array/string/inline
  & bucket strings, ISM intervals, TSM tiles) using the per-manager column
  index; `slice_array_value` applies inclusive, logical-dimension `blc`/`trc`
  to array cells (the casacore `getcolslice` semantics). Verified on the real
  fixtures (typed scalars+strings, tsm DATA slices, ism interval columns);
  `setmaxcachesize` is intrinsically a no-op (no caches).
- Column writes (§3): `WritableTable` builds a table incrementally — `create(schema)`, `addrows(n)`, `putcol`/`putcell` batches (the dask-ms MS-writing pattern, incl. per-row arrays for `putvarcol`), `setmaxcachesize` no-op, and `flush()` which assembles the on-disk files via `create_table`, filling missing scalar cells with their defaults. Since the Rust layer takes `RecordValue`s directly, the python-casacore object-array segfault wart is lifted by construction (the binding just converts). Verified: build an SSM+ISM+TSM table via addrows/putcol and read every value back.
- Metadata & descriptors — the §4 read side: `Table::getcoldesc(col)`,
  `getdesc()`, `getkeywords()`, and `getcolkeywords(col)` return exactly the
  dicts python-casacore produces (valueType names like `int`/`dcomplex`,
  logical `shape`/`_c_order` for array columns, keyword records incl. nested
  records). `RecordValue`/`TableRecord` gained JSON serialization. Verified
  byte-for-byte against real casacore on the typed/array fixtures plus a new
  `kw.tab` fixture with table keywords (VER/MAXROWS/NEST nested) and column
  keywords (UNITS/MULTI). Keyword *write* (putkeywords/removekeyword) is the
  next step.
- Keyword *write* side of §4: `WritableTable::putkeyword`/`putcolkeyword`/
  `removekeyword`/`removecolkeyword` (plus `TableRecord::set`/`remove` with
  data-type inference), with `write_record_data_values` now recursing into
  nested records per casacore `putData`. Round-trip test reproduces the
  `kw.tab` keywords (incl. the NEST→HH nested record) and casacore reads a
  casacure-written table's keywords back exactly.
- Subtable linkage (§4): `Table::getkeywords`/`getcolkeywords`/`getcoldesc`/
  `getdesc` expose `TpTable` keyword fields as the `"Table: <resolved path>"`
  strings python-casacore and dask-ms' `CasaFormat.is_subtable` expect —
  relative stored paths are joined against the directory containing the
  parent table and lexically normalized, resolving dynamically on read
  (verified by relocating a fixture tree). `WritableTable::putkeyword`/
  `putcolkeyword` with `RecordValue::Table` store relative `./subtable`
  references like casacore (absolute paths kept when outside the parent's
  directory), recursively into nested records. New `subs` fixture covers
  same-dir / subdir / outside cases; casacore reads casacure-written subtable
  links back exactly (incl. nested) and opens the linked tables (74/74 tests).
- TaQL subset (§5): a `taql` module with a tokenizer, recursive-descent
  parser and expression evaluator covering the dialect dask-ms generates and
  a DDL subset. `SELECT [UNIQUE] expr [AS name] FROM \$N [WHERE ...]
  [ORDERBY ... [DESC]] [GROUPBY ...] [LIMIT n]`, `SELECT *`, `ROWID()`,
  multi-key stable `ORDERBY` (DESC flips equal-key tie order like casacore),
  `WHERE` with word/operator `AND`/`OR`/`NOT` and arithmetic/comparison/
  functions over arbitrary user expressions, `GROUPBY` with `GROWID()`,
  `GROWID()[i]`, `GCOUNT()`, `GAGGR(col)`, `SELECT UNIQUE` (first-occurrence
  order), scalar subqueries `[SELECT ...]` and row lookups
  `[SELECT ...][expr]`, and DDL `CREATE TABLE path [NAME TYPE
  [NDIM=n, SHAPE=[...]] ...] LIMIT n` (casacore's type codes incl. I4/C8/S)
  for fixtures. Semantics verified against real casacore on the ordering
  probe (ORDERBY rowids, GROUPBY groups/aggregates, UNIQUE, subquery lookup)
  and via a DDL-created table that casacore reads back exactly; `ragged`
  GROUPBY groups return logically correct (unpadded) arrays, diverging from
  casacore's fixed-shape zero-padding quirk. 7 unit tests; helpers added:
  `TableRecord`/`ArrayValue::elements` JSON plumbing, `WritableTable::desc`.
- MS schema / descriptors (§6): `ms_schema.rs` vendors the canonical
  `required_ms_desc`/`complete_ms_desc` dicts for the main MS and 17
  subtables (generated from real casacore; `scripts/vendor_ms_schema.py`
  regenerate step in the comments). `TableDesc::from_desc_json` and a
  column-dict converter build descriptors from the python-casacore dict
  format. `ms::default_ms(path, extra_desc)` creates the main table (21
  required columns, MS_VERSION keyword, optional extra columns) plus the 12
  standard subtable directories inside it, each linked from the main table
  by `TpTable` keywords; `default_ms_subtable(name, path)` and
  `maketabdesc_from_json` round out the API. A JSON parser
  (`record::parse_json_record`) reconstructs typed `TableRecord`s from dict
  JSON (also serving the bindings layer), and keyword writes now support
  array fields (`write_array_value`, e.g. `QuantumUnits`). `table.f0i` is
  created for array columns even at zero rows. Verified end-to-end: casacore
  opens a casacure-created MS (MS_VERSION 2.0, 12 `Table:` links, TIME
  `QuantumUnits: ['s']`), writes variable `DATA` and ANTENNA NAME/POSITION
  into it and reads them back exactly. 6 new unit tests (70/70 unit + 15
  fixture in this release).
- casacure-python bindings (§7): a `casacure.tables` submodule exposing the
  python-casacore surface dask-ms uses — `table(...)` (create/open, numpy
  `getcol`/`getcolnp`/`getcolslice`/`getcolslicenp`, `getcell`/
  `getcellslice`/`getvarcol`, `putcol`/`putcolnp`/`putcolslice`/
  `putvarcol`/`putcell`, `addrows`, keyword get/set/remove incl. nested
  records and arrays, `getcoldesc`/`getdminfo`/`nrows`/`colnames`/
  `iswritable`, advisory `lock`/`unlock`, no-op `setmaxcachesize`), plus
  `taql(...)`, `default_ms`, `default_ms_subtable`, `required_ms_desc` /
  `complete_ms_desc` and the type-mapping helpers. Array shape conventions
  match casacore exactly: fixed-shape columns read/write in the logical
  (c-order) orientation with the descriptor shape reversed; variable-shape
  columns as given; strings as lists / `{"shape","array"}` dicts. `table.f0i`
  created for array columns at zero rows; `TableDesc::from_desc_json`
  reverses fixed `shape` keys. Fixed a keyword-record write bug: nested
  keyword records are framed when the *field's* sub-descriptor is empty
  (casacore frames them even for non-empty value descs) — verified by
  re-reading casacore-written keyword tables through the write-back path.
  Interop-gated: casacure-created fixed/variable tables read identically in
  casacore and vice versa (written with pyo3/numpy 0.26; install with
  maturin).
- dask-ms integration run (§7): `tests/daskms_smoke.py` drives dask-ms's
  `xds_from_table`/`xds_to_table` against the casacure backend through a
  `casacore.tables` shim — read (`SELECT ROWID() … ORDERBY` taql + `getcolnp`)
  and write-back verified against real casacore, including the `group_cols`
  GROUPBY partitioning path (GROWID/GCOUNT/GAGGR). Fixes surfaced: `getcell`
  returns just the cell shape (no leading row singleton, matching casacore);
  `getcolnp` maps scalar cells by the buffer dtype (was zero-filling them).
- Full dask-ms MS lifecycle on casacure (§7): `xds_to_ms`/`xds_from_ms`
  now work end-to-end — dask-ms creates an MS from scratch (via our
  `default_ms`, which now returns a context-manager table and accepts the
  `tabdesc=`/`dminfo=` kwargs dask-ms passes; `required/complete_ms_desc`
  take an optional name), writes the dataset columns, and reads them back
  through `xds_from_ms` (MS-schema dims + FIELD_ID/DATA_DESC_ID grouping),
  cross-checked against real casacore (12 subtable dirs, correct values).
  `WritableTable::flush` now fills unwritten array cells with casacore's
  defaults (zeros for fixed shape, empty for variable) instead of failing —
  required for dask-ms's addrows-before-putcol write pattern (was
  `NoDefault`); 85/85 tests still pass.
- dask-ms's own `example_ms()` fixture factory now runs entirely on casacure
  (§7): the shimmed `casacore.tables` builds the main MS plus the
  ANTENNA/POLARIZATION/SPECTRAL_WINDOW/FIELD/DATA_DESCRIPTION subtables,
  and `xds_from_ms` reads the result back (10 rows, DATA (10,16,4)
  complex64). Bindings gained `ms::SUBTABLE` path syntax, int64/UInt array
  `putcol` support, and `default_ms` now returns a writable context-manager
  main table.
- dask-ms chunked/sliced and varcol writes (§7): `putcolslice` now overlays
  a chan/corr-chunked array into the fixed cell at logical blc..trc (the
  multi-call pattern dask-ms uses for data written in slices) —
  `test_dataset_create_table` passes; default cells for fixed-shape array
  columns are built in the logical (as-given) orientation to match real
  cells; `putcol` accepts the `{"rN": value}` dict form and numpy numeric
  scalars (np.int64 etc.) so dask-ms's SPW/row-grouping setup code runs.
- SSM multidim string-**array** cells (§1/§3, previously unsupported): these
  columns store the whole cell in the string buckets — a 12-byte
  (bucket, offset, len) reference in the data file (not the f0i array
  index), with bucket content `[ndim][CASA dims][filled flag][len-prefixed
  strings]` per `SSMStringHandler::put(Array<String>&)` (decoded from the
  casacore source + real files). Reader + writer implemented; casacore
  multidim-string tables read byte-identically and our written tables read
  in casacore; dask-ms's `test_dataset_multidim_string_column` passes
  (incl. `getcol` dicts with the row dim and per-row splitting of the
  `{"shape","array"}` write form).
- `addcols` (§3/§7): `WritableTable::addcol` + binding `table.addcols(dict,
  dminfo=...)` — dask-ms's `test_dataset_add_column` suite passes (8 passed +
  2 xpassed), including array, string, boolean, int16/uint32 columns added to
  an existing table and read back by casacore. Supporting fixes:
  - **TiledColumnStMan Bool tiles** written (1 byte/element, matching the
    tile reader) — previously rejected;
  - **Bool scalar storage** confirmed as byte-per-row (a 100-row casacore
    table reads aligned); the StandardStMan bucket layout was wrongly
    bit-packing Bool (bits=1) which overflowed wide bool tables — fixed;
  - **empty array cells** (null/offset-0 references casacore writes) read as
    empty arrays instead of erroring — unblocked write-back of real MS files.
- **dask-ms suite green**: the full dask-ms 0.2.32 test run via the
  `casacore.tables` shim now passes **104 combined** (test_table_proxy 14/14,
  test_dataset 33/33 incl. `test_write_dict_data`/`test_row_grouping`,
  test_dataset_keywords 10/10, ordering/table/columns). Fixes that closed the
  last gaps:
  - **`putvarcol` varcol semantics**: dict values are full per-row cells, so
    the leading dimension is kept (putcol still drops the row dim) — matches
    casacore's getvarcol `(1,n,...)` returning cells and the `(1,n)` write
    requirement; value-mismatch in `test_write_dict_data` gone.
  - **`taql CREATE ... [NDIM=n]`** creates a *variable* array column
    (previously only `SHAPE=[...]` did; bare `[NDIM=1]` wrongly made a scalar);
    the table.dat desciption now records the declared `ndim` for variable
    columns (was 0). Matches real casacore's getcoldesc (`ndim`, `_c_order`).
  - **`getcell` on a variable array column strips the leading row singleton**
    (casacore returns the exemplar without the while-storage `1`); `getvarcol`
    keeps it — fixed the ndim/exemplar mismatch that dropped CHAN_FREQ in
    `test_row_grouping`.
  - **keyword dict stability**: `getkeywords`/`getcolkeywords`/`_getdesc`
    build the dict directly from the `TableRecord` (no JSON float round-trip,
    so `MS_VERSION` stays a float) and resolve `TpTable` fields to
    `"Table: <abs-path>"` like python-casacore (`test_dataset_keywords` 10/10).

- **dask-ms's entire test suite passes**: **219 passed / 0 failed**
  (all of `daskms/tests/` via the `casacore.tables` shim: dataset, keywords,
  ordering, table, columns, table_proxy, ms_creation, ms_read_and_update,
  dataset_schema, columns, array_api_utils, storage, stress, patterns,
  optimisation, optional, multiton, utils, table_schemas). Major changes that
  closed the last gaps:
  - **live data-manager reads**: read-only `table()` handles re-parse the disk
    on every read instead of serving a stale snapshot (a long-lived read
    handle now sees later writes, like casacore) — `test_ms_update`'s
    write-then-read cycles pass.
  - **process-wide shared writable state**: all writable handles of a table
    directory share one materialised cell store + read snapshot (strong refs
    in a global registry), so dask-ms's parallel per-chunk column writes merge
    instead of one flush clobbering another's — `test_ms_update`/`ms_creation`
    pass.
  - **eager persistence**: every mutating binding call (putcell/putcol/
    putvarcol/putcolslice/addrows/addcols/keywords) flushes immediately, so
    writes survive without an explicit `close()` (python-casacore proxy
    `putcol` does not flush) — `test_ms_update` passes.
  - **numeric dtype coercion in putcol**: incoming ndarrays are cast to the
    column element type (complex64 -> dcomplex etc., like casacore); complex
    arrays previously fell into the string write path and corrupted the SSM —
    `test_array_protocol_write`/`test_fake_{cupy,torch}_gpu_write` pass.
  - **taql SELECT projections** copy array/record cells verbatim (TqValue
    could not round-trip complex/array cells — it flattened shapes and erased
    values) — `test_ms_read` passes; empty taql results no longer panic.
  - **record columns** (`SOURCE_MODEL`, valueType "record"): descriptor
    parsing, `default_ms_subtable` creating from the provided desc and
    returning a context manager, and SSM storage of serialised record cells —
    `test_ms_create` passes.
  - **`ndim: -1` = variable array column** (casacore semantics: any `ndim`
    key, including -1, marks an array column); `getcell` strips the leading
    row singleton when it restores the declared rank; the vendored `ms_schema`
    regenerated from real casacore with correct `ndim`/`_c_order` on all
    array columns.

- **upstream store-dispatch prototype validated**: an env-gated
  `DASK_MS_BACKEND=casacure` alias in dask-ms (`casacore.tables` ->
  `casacure.tables` via `sys.modules`) lets dask-ms use casacure **directly,
  without the `casacore` shim**; the full dask-ms 0.2.32 suite passes
  219/219 that way. The change is ~10 lines in `daskms/__init__.py`; the
  remaining work is submitting it upstream.
- **real-casacore interop verified end-to-end**: python-casacore creates an MS
  (with `addcols` DATA); dask-ms reads it through the shim, doubles DATA /
  bumps TIME, writes back; real python-casacore re-opens the result and reads
  back the exact modified values with all 22 main-table columns intact.

- **Python 3.14 support** (pyo3 0.27.2 + numpy 0.27):
  - the extension builds and imports on Python 3.14.7; the full dask-ms 0.2.32
    suite passes 219/219 on 3.14 (direct backend, no shim) as well as 3.13;
  - `downcast` -> `Bound::cast` across the bindings (downcast is deprecated in
    pyo3 0.27), zero build warnings;
  - `requires-python` widened to `>=3.9,<3.15` with the 3.14 classifier;
  - publish workflow: macOS/Windows now build one wheel per CPython version
    (3.10-3.14) and Linux manylinux covers 3.9-3.14; verified a
    `casacure-0.1.0-cp314-cp314-manylinux_2_34_x86_64.whl` installs and
    round-trips a table.

- **crates/casacure README**: added a crate-level `README.md` (description,
  features, Rust usage examples, license) and wired the author metadata
  through the workspace (`authors = ["Tim Molteno <tim@elec.ac.nz>"]` in
  `[workspace.package]`, `authors.workspace = true` + `readme` + `keywords`
  on the crate); pyproject author email corrected to tim@elec.ac.nz. Serves
  the crates.io package listing (next release after 0.1.0, which is live).

- `table` module: `parse_table_header` parses the `table.dat` root object
- `table` module: `parse_table_header` parses the `table.dat` root object
  (`Table` v2/v3: row count, data-file endianness flag, table kind) — 5 unit
  tests plus a manifest-driven fixture test asserting the header of the real
  casacore-written `typed.tab` (nrows and host byte order now recorded in
  `tests/fixtures/manifest.json` by `tests/make_fixtures.py`).
- `record` module: full recursive `TableRecord`/`RecordDesc` parsing —
  all 31 `DataType` codes, scalar values, framed `"Array<...>"` v3 arrays
  (incl. bit-packed Bool arrays), nested records (framed and bare),
  `TpTable` references — 4 unit tests.
- `tabledesc` module: `parse_table_desc` parses the `TableDesc` v2 object
  (name/version/comment, public + private keyword records, ColumnDescSet)
  and each `ColumnDesc` (name, comment, data manager type/group, dtype,
  options, ndim, IPosition shape, keywords, scalar default value / array
  flag). `parse_table_dat` parses a whole `table.dat`. Fixture test verifies
  all 10 columns of the casacore-written `typed.tab` (names, value types,
  StandardStMan data manager, scalar kind).
- `columnset` module: parses the data-manager info following `TableDesc` in
  `table.dat` — `ColumnSet` version (negative version scheme: -2 reads a
  `u32` row count, -3 a `u64` row count plus storage option + block size),
  data-manager list (type + sequence number), per-column `PlainColumn`
  bindings (scalar/record vs array with optional shape column), and the
  per-manager opaque spec blobs. StandardStMan's framed `"SSM"` object is
  decoded into the manager name and the `"Block"`-framed column-offset /
  column-index-map tables; other data-manager types keep their raw blob.
  `parse_table_dat` now returns the full `TableDat` (header, desc,
  column_set). `aipsio` gained a raw-opaque-block reader. 7 unit tests;
  fixture test asserts the real casacore `typed.tab` ColumnSet (version 2,
  one StandardStMan DM at seq 0, all 10 scalar bindings, SSM offsets
  `[0,4,36,100,228,356,484,740,996,1508]`, zero index map).
