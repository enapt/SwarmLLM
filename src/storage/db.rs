use std::collections::HashMap;
use std::path::Path;
use std::sync::Arc;

use redb::{ReadableDatabase, ReadableTable, TableDefinition};

use crate::error::SwarmError;

/// Critical trees to check during integrity verification.
///
/// `pool_state` is included because a corrupt entry causes the pool
/// manager's restore_state to silently drop the membership and gossip as
/// a standalone node — pool members would then see the owner as departed.
/// `credit_txns` is included because dedup integrity is the only thing
/// preventing CreditTransaction replay across restart.
/// `pool_removal_replays` is included because a corrupt entry would let a
/// previously-processed PoolRemoval replay successfully (R105) — re-evicting
/// the member.
/// `pool_invite_codes` is included because a corrupt consumed-flag entry
/// could allow a one-time invite code to be reused.
///
/// `model_meta` is the tree model manifests are STORED in (startup reloads
/// them from it, the delete handler removes from it). This list named
/// `manifests`, which nothing writes, so the check validated an empty tree and
/// never looked at a stored manifest — found 2026-10-02 by a docs-against-code
/// review.
const CRITICAL_TREES: &[&str] = &[
    "model_meta",
    "credits",
    "nicknames",
    "pool_state",
    "credit_txns",
    "pool_removal_replays",
    "pool_invite_codes",
];

/// R138 — strict per-tree type validation for `check_integrity`.
///
/// R105 flagged that the previous JSON-only check (deserialise into
/// `serde_json::Value`) lets type mismatches pass — e.g. a `bool` payload
/// landing in a tree whose contract is "JSON object" parses as valid JSON
/// and gets counted as healthy. With each tree now single-typed (R138
/// moved private/offline mode out of `pool_state`), we can enforce the
/// type contract at integrity-check time.
///
/// Layering note: db.rs only depends on `swarmllm_types` (the upstream
/// shared-types crate, NO `crate::` reverse deps); types defined in
/// higher modules fall through to JSON-shape validation rather than
/// pull a non-existent type-erased registry. The `pool_invite_codes`
/// tree is one such case — see below.
fn validate_strict(tree: &str, value: &[u8]) -> bool {
    match tree {
        "model_meta" => serde_json::from_slice::<swarmllm_types::ModelManifest>(value).is_ok(),
        "credits" => serde_json::from_slice::<swarmllm_types::CreditBalance>(value).is_ok(),
        "nicknames" => serde_json::from_slice::<swarmllm_types::NicknameRecord>(value).is_ok(),
        "pool_state" => serde_json::from_slice::<swarmllm_types::PoolState>(value).is_ok(),
        "credit_txns" => serde_json::from_slice::<swarmllm_types::CreditTransaction>(value).is_ok(),
        // pool_removal_replays stores raw i64 timestamps as keyed records
        // (see pool/manager/mod.rs::process_pool_removal). serde_json
        // deserialises a JSON number into i64 — strict enough to catch
        // a stray non-numeric payload that would otherwise pass JSON-shape.
        "pool_removal_replays" => serde_json::from_slice::<i64>(value).is_ok(),
        // pool_invite_codes stores PoolInviteCode (defined in
        // src/pool/types.rs, NOT in swarmllm_types). Cross-layer import
        // would invert the storage→pool dep, so this tree falls through
        // to JSON-shape validation. Acceptable: a structural mismatch
        // still trips the existing per-key load path in
        // pool/manager/mod.rs::restore_state where the strict type IS
        // available — the integrity scan here is defence-in-depth, not
        // the only line.
        _ => serde_json::from_slice::<serde_json::Value>(value).is_ok(),
    }
}

/// Single redb table storing all logical trees via composite keys.
/// Key format: "{tree_name}\0{key}" (NUL separator).
const DATA_TABLE: TableDefinition<&[u8], &[u8]> = TableDefinition::new("data");

/// Per-tree integrity status.
#[derive(Debug, Clone)]
pub struct TreeStatus {
    pub total_entries: usize,
    pub valid_entries: usize,
    pub corrupt_entries: usize,
}

/// Result of a full database integrity check.
#[derive(Debug, Clone)]
pub struct IntegrityReport {
    pub trees: HashMap<String, TreeStatus>,
    pub total_corrupt: usize,
}

/// Build a composite key: "{tree}\0{key}".
/// Panics if tree or key contain NUL bytes (would cause cross-tree collisions).
fn make_key(tree: &str, key: &str) -> Vec<u8> {
    // Defensive: strip NUL from tree name to prevent cross-tree key collisions.
    // Tree names are always compile-time string literals — this guard is a safety net.
    debug_assert!(
        !tree.contains('\0'),
        "DB tree name must not contain NUL bytes"
    );
    let mut k = Vec::with_capacity(tree.len() + 1 + key.len());
    k.extend_from_slice(tree.as_bytes());
    k.push(0);
    // Strip NUL bytes from key defensively (gossip-sourced model IDs)
    k.extend(key.as_bytes().iter().filter(|&&b| b != 0));
    k
}

/// Build the start of a tree prefix range (inclusive): "{tree}\0".
fn tree_range_start(tree: &str) -> Vec<u8> {
    let mut k = Vec::with_capacity(tree.len() + 1);
    k.extend_from_slice(tree.as_bytes());
    k.push(0);
    k
}

/// Build the end of a tree prefix range (exclusive): "{tree}\x01".
fn tree_range_end(tree: &str) -> Vec<u8> {
    let mut k = Vec::with_capacity(tree.len() + 1);
    k.extend_from_slice(tree.as_bytes());
    k.push(1);
    k
}

/// Extract the sub-key from a composite key (everything after the first NUL byte).
fn extract_subkey(composite: &[u8]) -> Option<&[u8]> {
    composite
        .iter()
        .position(|&b| b == 0)
        .map(|pos| &composite[pos + 1..])
}

/// Wrapper around redb embedded database.
///
/// Uses a single redb table with composite keys ("{tree}\0{key}") to emulate
/// a named-tree pattern. All values are stored as raw bytes (typically JSON).
#[derive(Clone)]
pub struct Database {
    inner: Arc<redb::Database>,
    /// Holds the temp directory (or temp file guard) alive for `open_temp()`
    /// databases. `Arc` lets the guard survive across Database clones;
    /// the last drop releases the underlying file.
    _temp_dir: Option<Arc<dyn std::any::Any + Send + Sync>>,
    /// Test-only: the tree whose writes are made to fail, or `"*"` for all
    /// of them. See `set_write_failure`.
    ///
    /// `Arc` so the switch is shared by every clone — the subsystem under
    /// test holds its own clone of the `Database`, and a flag that did not
    /// reach it would silently inject nothing.
    #[cfg(any(test, debug_assertions))]
    fail_writes_to: Arc<arc_swap::ArcSwapOption<String>>,
    /// Test-only: run just before every commit — where a test counts commits
    /// or checks what the writer still holds while the disk is waited for.
    /// Shared by every clone, like `fail_writes_to`. See `on_commit`.
    #[cfg(test)]
    before_commit: Arc<arc_swap::ArcSwapOption<CommitHook>>,
}

/// What `Database::on_commit` runs before each commit (tests only).
#[cfg(test)]
pub(crate) type CommitHook = Box<dyn Fn() + Send + Sync>;

/// RAII guard for `open_temp()` files — removes the path on drop so test
/// runs don't leak redb files into the system temp directory.
///
/// Carries the same `cfg` gate as its only constructor. Without it, release
/// builds (no `test`, no `debug_assertions`) compile the struct with nothing
/// left to construct it and warn `struct TempFileGuard is never constructed`.
/// `cargo clippy --all-targets` hides that, because building the test targets
/// re-enables `open_temp` — so it only ever showed up in a plain
/// `cargo build --release`.
#[cfg(any(test, debug_assertions))]
struct TempFileGuard(std::path::PathBuf);

#[cfg(any(test, debug_assertions))]
impl Drop for TempFileGuard {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

/// Why a start could not open the database: the folder HELD by another
/// running node, told apart from every other failure by redb's own error kind,
/// never by the message. Only the first is a second launch
/// (`cli::run::second_start`, #538 (3)); a corrupt or unreadable database is
/// the error it was, never a quiet exit behind a browser window (security
/// review, 2026-12-06). Prior art: Syncthing's `syncthingMain` branches on its
/// held lock alone, and every other start failure exits with its error.
#[derive(Debug)]
pub enum OpenFailure {
    HeldByAnother(SwarmError),
    Other(SwarmError),
}

impl From<OpenFailure> for SwarmError {
    fn from(failure: OpenFailure) -> Self {
        match failure {
            OpenFailure::HeldByAnother(e) | OpenFailure::Other(e) => e,
        }
    }
}

impl Database {
    /// Open (or create) the redb database at `data_dir/db.redb`.
    ///
    /// If the file uses an old format, it is deleted and recreated.
    pub fn open(data_dir: &Path) -> Result<Self, SwarmError> {
        Self::open_for_a_start(data_dir).map_err(SwarmError::from)
    }

    /// [`Self::open`], saying whether another running node holds the folder.
    pub fn open_for_a_start(data_dir: &Path) -> Result<Self, OpenFailure> {
        let db_path = data_dir.join("db.redb");
        let inner = match redb::Database::create(&db_path) {
            Ok(db) => db,
            Err(redb::DatabaseError::UpgradeRequired(version)) => {
                let backup_path = db_path.with_extension("redb.bak");
                tracing::warn!(
                    old_version = version,
                    backup = %backup_path.display(),
                    "Old redb v{version} database found; backing up and recreating"
                );
                if let Err(e) = std::fs::rename(&db_path, &backup_path) {
                    tracing::error!(error = %e, "Failed to backup old database — deleting");
                    let _ = std::fs::remove_file(&db_path);
                }
                redb::Database::create(&db_path).map_err(|e| {
                    OpenFailure::Other(SwarmError::Database(format!(
                        "Failed to create {}: {e}",
                        db_path.display()
                    )))
                })?
            }
            // redb locks the file: another SwarmLLM is running on this folder.
            // Said in those words first (FUTURE_WORK #538 (3)), and redb's own
            // after them, which harnesses and people grep a log for to catch a
            // second daemon (gotchas #497, #1005).
            Err(e @ redb::DatabaseError::DatabaseAlreadyOpen) => {
                return Err(OpenFailure::HeldByAnother(SwarmError::Database(format!(
                    "SwarmLLM is already running with the data folder {}. Stop that \
                     one first, or start this one with -d and another folder. ({e})",
                    data_dir.display()
                ))));
            }
            Err(e) => {
                return Err(OpenFailure::Other(SwarmError::Database(format!(
                    "Failed to open {}: {e}",
                    db_path.display()
                ))));
            }
        };
        // SEC: enforce 0o600 on Unix. The redb file holds plaintext credit
        // balances, peer trust scores, and manifest metadata (provider keys
        // are encrypted, but the rest is sensitive). Process umask defaults
        // to 0o022 on most distros, leaving the file world-readable.
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            if let Err(e) =
                std::fs::set_permissions(&db_path, std::fs::Permissions::from_mode(0o600))
            {
                tracing::warn!(path = %db_path.display(), error = %e, "Failed to chmod db.redb to 0600");
            }
        }
        tracing::debug!(path = %db_path.display(), "DIAG: db_open");

        let db = Self {
            inner: Arc::new(inner),
            _temp_dir: None,
            #[cfg(any(test, debug_assertions))]
            fail_writes_to: Arc::new(arc_swap::ArcSwapOption::empty()),
            #[cfg(test)]
            before_commit: Arc::new(arc_swap::ArcSwapOption::empty()),
        };
        Ok(db)
    }

    /// Open a temporary database (for testing).
    ///
    /// Creates a uniquely-named database in the system temp directory. The
    /// path is held alive by `_temp_dir` via a small RAII guard that removes
    /// the file when the last `Database` clone drops, so test runs don't
    /// leak redb files into `/tmp`.
    ///
    /// SEC: kept `pub` only because integration tests in `tests/` are
    /// separate crates that can't see `pub(crate)` items. `#[cfg(test)]`
    /// alone wouldn't cover them either. The `#[cfg(any(test, debug_assertions))]`
    /// gate stops it from compiling into release builds — production
    /// callers cannot accidentally create an unprotected, non-0o600
    /// database in `/tmp`.
    #[cfg(any(test, debug_assertions))]
    #[doc(hidden)]
    pub fn open_temp() -> Result<Self, SwarmError> {
        let temp_path =
            std::env::temp_dir().join(format!("swarmllm_test_{}.redb", uuid::Uuid::new_v4()));
        let inner = redb::Database::create(&temp_path)
            .map_err(|e| SwarmError::Database(format!("Failed to create temp db: {e}")))?;
        Ok(Self {
            inner: Arc::new(inner),
            _temp_dir: Some(Arc::new(TempFileGuard(temp_path))),
            fail_writes_to: Arc::new(arc_swap::ArcSwapOption::empty()),
            #[cfg(test)]
            before_commit: Arc::new(arc_swap::ArcSwapOption::empty()),
        })
    }

    /// Run `hook` just before every commit from now on, or stop (`None`).
    /// Tests only: it is where a test sees how many commits a call makes and
    /// what the caller still holds while the commit waits for the disk.
    #[cfg(test)]
    pub(crate) fn on_commit(&self, hook: Option<CommitHook>) {
        self.before_commit.store(hook.map(Arc::new));
    }

    /// Make writes to one tree fail, or stop doing so (testing only).
    /// `Some("*")` fails every tree; `None` disarms.
    ///
    /// A persist failure is the hazard several subsystems reason about in
    /// comments — "if the DB write fails, revert so we don't double-refund on
    /// restart" — and until this existed there was no way to make one happen,
    /// so those reverts were argued for and never exercised. One of the three
    /// in `credit::escrow` turned out not to be there at all.
    ///
    /// **It is scoped to a tree because failing every write is a different
    /// experiment.** The interesting failure is a partial one: a subsystem
    /// writes its own state and then moves a balance, and only the first
    /// write fails. Failing both hides the bug, because the balance move
    /// reverts itself (`apply_credit_direct_noted`) and the books come out
    /// even — which is how this instrument first reported the escrow
    /// double-pay as absent.
    ///
    /// Carries the same `cfg` gate and the same reasoning as `open_temp`
    /// above: integration tests are separate crates, so `#[cfg(test)]` alone
    /// would not reach them, and the gate keeps it out of release builds.
    #[cfg(any(test, debug_assertions))]
    #[doc(hidden)]
    pub fn set_write_failure(&self, tree: Option<&str>) {
        self.fail_writes_to
            .store(tree.map(|t| Arc::new(t.to_string())));
    }

    /// Open a write transaction, run `f` on the data table, commit on
    /// `Ok`, rollback (drop) on `Err`. Removes the open-write/open-table/
    /// commit boilerplate from every mutating method (R96).
    // `tree_name` is read only by the cfg-gated fault injection below, so a
    // release build (no `test`, no `debug_assertions`) correctly reports it
    // unused — the same configuration-dependent warning `TempFileGuard` above
    // carries, and the trap gotcha #264 records: acting on it here would
    // delete the parameter the test builds need. Nothing local sees it;
    // `cargo clippy --all-targets` re-enables the gate.
    #[cfg_attr(
        not(any(test, debug_assertions)),
        allow(unused_variables, clippy::used_underscore_binding)
    )]
    fn with_write_table<R>(
        &self,
        tree_name: &str,
        f: impl FnOnce(&mut redb::Table<'_, &'static [u8], &'static [u8]>) -> Result<R, SwarmError>,
    ) -> Result<R, SwarmError> {
        // Injected failure sits HERE, at the one choke point every mutating
        // method goes through, so a test cannot fail one write path and leave
        // another quietly working. `tree_name` is a parameter only so this
        // check can be scoped; nothing else in the transaction uses it.
        #[cfg(any(test, debug_assertions))]
        if let Some(armed) = self.fail_writes_to.load_full() {
            if armed.as_str() == "*" || armed.as_str() == tree_name {
                return Err(SwarmError::Database(format!(
                    "injected write failure for tree {tree_name}"
                )));
            }
        }
        // A commit waits for the disk (redb syncs it with `fdatasync`), and a
        // write transaction waits for the one before it: both block the
        // thread. On a Tokio worker that held whichever task the worker had
        // just woken — the network loop, typically — in the worker's LIFO
        // slot, which no other worker may steal, for as long as the disk took:
        // 0.2-2.6 s stalls of the network loop while this machine's disk was
        // busy (#314; sampled, a runtime worker in syscall 75 through 6 of 8
        // stalls). `block_in_place` hands that queue, the LIFO slot included,
        // to another thread first — tokio 1.53's `block_in_place` moves the
        // slot's task to the stealable queue. Gotcha #831 was the same
        // mechanism with `nvidia-smi`. A task that commits still waits for its
        // own commit; the network loop must not commit at all (`peer_cache`).
        crate::inference::executor::without_starving_the_runtime(|| {
            let txn = self
                .inner
                .begin_write()
                .map_err(|e| SwarmError::Database(e.to_string()))?;
            let result = {
                let mut table = txn
                    .open_table(DATA_TABLE)
                    .map_err(|e| SwarmError::Database(e.to_string()))?;
                f(&mut table)?
            };
            #[cfg(test)]
            if let Some(hook) = self.before_commit.load_full() {
                hook();
            }
            txn.commit()
                .map_err(|e| SwarmError::Database(e.to_string()))?;
            Ok(result)
        })
    }

    /// Store a JSON-serializable value.
    pub fn put_json<T: serde::Serialize>(
        &self,
        tree_name: &str,
        key: &str,
        value: &T,
    ) -> Result<(), SwarmError> {
        let k = make_key(tree_name, key);
        let bytes = serde_json::to_vec(value)?;
        self.with_write_table(tree_name, |table| {
            table
                .insert(k.as_slice(), bytes.as_slice())
                .map_err(|e| SwarmError::Database(e.to_string()))?;
            Ok(())
        })
    }

    /// Store several JSON-serializable values in ONE commit. A commit waits
    /// for the disk (`fdatasync`); N rows written with `put_json` wait for it
    /// N times — under a busy disk ~95 ms each (#314, 2026-11-02). Nothing is
    /// written if any value fails to serialize; an empty batch commits nothing.
    pub fn put_json_many<'a, T: serde::Serialize + 'a>(
        &self,
        tree_name: &str,
        rows: impl IntoIterator<Item = (&'a str, &'a T)>,
    ) -> Result<(), SwarmError> {
        let rows = rows
            .into_iter()
            .map(|(key, value)| Ok((make_key(tree_name, key), serde_json::to_vec(value)?)))
            .collect::<Result<Vec<_>, SwarmError>>()?;
        if rows.is_empty() {
            return Ok(());
        }
        self.with_write_table(tree_name, |table| {
            for (k, bytes) in &rows {
                table
                    .insert(k.as_slice(), bytes.as_slice())
                    .map_err(|e| SwarmError::Database(e.to_string()))?;
            }
            Ok(())
        })
    }

    /// Load a JSON-deserializable value.
    pub fn get_json<T: serde::de::DeserializeOwned>(
        &self,
        tree_name: &str,
        key: &str,
    ) -> Result<Option<T>, SwarmError> {
        let k = make_key(tree_name, key);
        let read_txn = self
            .inner
            .begin_read()
            .map_err(|e| SwarmError::Database(e.to_string()))?;
        let table = match read_txn.open_table(DATA_TABLE) {
            Ok(t) => t,
            Err(redb::TableError::TableDoesNotExist(_)) => return Ok(None),
            Err(e) => return Err(SwarmError::Database(e.to_string())),
        };
        match table
            .get(k.as_slice())
            .map_err(|e| SwarmError::Database(e.to_string()))?
        {
            Some(guard) => {
                let val = serde_json::from_slice(guard.value())?;
                Ok(Some(val))
            }
            None => Ok(None),
        }
    }

    /// Iterate all values in a named tree, deserializing each as JSON.
    pub fn iter_json<T: serde::de::DeserializeOwned>(
        &self,
        tree_name: &str,
    ) -> Result<Vec<T>, SwarmError> {
        let start = tree_range_start(tree_name);
        let end = tree_range_end(tree_name);
        let read_txn = self
            .inner
            .begin_read()
            .map_err(|e| SwarmError::Database(e.to_string()))?;
        let table = match read_txn.open_table(DATA_TABLE) {
            Ok(t) => t,
            Err(redb::TableError::TableDoesNotExist(_)) => return Ok(Vec::new()),
            Err(e) => return Err(SwarmError::Database(e.to_string())),
        };

        let mut results = Vec::new();
        let range = table
            .range(start.as_slice()..end.as_slice())
            .map_err(|e| SwarmError::Database(e.to_string()))?;

        for entry in range {
            let (key_guard, val_guard) = entry.map_err(|e| SwarmError::Database(e.to_string()))?;
            match serde_json::from_slice(val_guard.value()) {
                Ok(val) => results.push(val),
                Err(e) => {
                    let subkey = extract_subkey(key_guard.value())
                        .and_then(|b| std::str::from_utf8(b).ok())
                        .unwrap_or("<non-utf8>");
                    tracing::warn!(
                        tree = tree_name,
                        key = subkey,
                        error = %e,
                        "Failed to deserialize entry in iter_json, skipping"
                    );
                }
            }
        }
        Ok(results)
    }

    /// Iterate all key-value pairs in a named tree, returning (subkey_string, deserialized_value).
    pub fn get_all_json<T: serde::de::DeserializeOwned>(
        &self,
        tree_name: &str,
    ) -> Result<Vec<(String, T)>, SwarmError> {
        let start = tree_range_start(tree_name);
        let end = tree_range_end(tree_name);
        let read_txn = self
            .inner
            .begin_read()
            .map_err(|e| SwarmError::Database(e.to_string()))?;
        let table = match read_txn.open_table(DATA_TABLE) {
            Ok(t) => t,
            Err(redb::TableError::TableDoesNotExist(_)) => return Ok(Vec::new()),
            Err(e) => return Err(SwarmError::Database(e.to_string())),
        };

        let mut results = Vec::new();
        let range = table
            .range(start.as_slice()..end.as_slice())
            .map_err(|e| SwarmError::Database(e.to_string()))?;

        for entry in range {
            let (key_guard, val_guard) = entry.map_err(|e| SwarmError::Database(e.to_string()))?;
            let subkey = extract_subkey(key_guard.value())
                .and_then(|b| std::str::from_utf8(b).ok())
                .unwrap_or("")
                .to_string();
            match serde_json::from_slice(val_guard.value()) {
                Ok(val) => results.push((subkey, val)),
                Err(e) => {
                    tracing::warn!(
                        tree = tree_name,
                        key = %subkey,
                        error = %e,
                        "Failed to deserialize entry in get_all_json, skipping"
                    );
                }
            }
        }
        Ok(results)
    }

    /// Stream every JSON-encoded record in a tree through `f` without
    /// materialising a full `Vec`. Lets the caller maintain a bounded
    /// data structure (heap, top-k cache, running aggregate) so listings
    /// over large trees stay O(N) in time but O(k) in memory.
    /// Skipping is mid-flight: deserialization failures emit a warning
    /// and continue, matching `iter_json` / `get_all_json` semantics.
    pub fn for_each_json<T, F>(&self, tree_name: &str, mut f: F) -> Result<(), SwarmError>
    where
        T: serde::de::DeserializeOwned,
        F: FnMut(&str, T),
    {
        let start = tree_range_start(tree_name);
        let end = tree_range_end(tree_name);
        let read_txn = self
            .inner
            .begin_read()
            .map_err(|e| SwarmError::Database(e.to_string()))?;
        let table = match read_txn.open_table(DATA_TABLE) {
            Ok(t) => t,
            Err(redb::TableError::TableDoesNotExist(_)) => return Ok(()),
            Err(e) => return Err(SwarmError::Database(e.to_string())),
        };
        let range = table
            .range(start.as_slice()..end.as_slice())
            .map_err(|e| SwarmError::Database(e.to_string()))?;
        for entry in range {
            let (key_guard, val_guard) = entry.map_err(|e| SwarmError::Database(e.to_string()))?;
            let subkey = extract_subkey(key_guard.value())
                .and_then(|b| std::str::from_utf8(b).ok())
                .unwrap_or("");
            match serde_json::from_slice::<T>(val_guard.value()) {
                Ok(val) => f(subkey, val),
                Err(e) => {
                    tracing::warn!(
                        tree = tree_name,
                        key = %subkey,
                        error = %e,
                        "Failed to deserialize entry in for_each_json, skipping"
                    );
                }
            }
        }
        Ok(())
    }

    /// Iterate all raw key-value pairs in a named tree.
    /// Returns (sub_key_bytes, value_bytes) pairs.
    #[allow(clippy::type_complexity)]
    pub fn iter_raw(&self, tree_name: &str) -> Result<Vec<(Vec<u8>, Vec<u8>)>, SwarmError> {
        let start = tree_range_start(tree_name);
        let end = tree_range_end(tree_name);
        let read_txn = self
            .inner
            .begin_read()
            .map_err(|e| SwarmError::Database(e.to_string()))?;
        let table = match read_txn.open_table(DATA_TABLE) {
            Ok(t) => t,
            Err(redb::TableError::TableDoesNotExist(_)) => return Ok(Vec::new()),
            Err(e) => return Err(SwarmError::Database(e.to_string())),
        };

        let mut results = Vec::new();
        let range = table
            .range(start.as_slice()..end.as_slice())
            .map_err(|e| SwarmError::Database(e.to_string()))?;

        for entry in range {
            let (key_guard, val_guard) = entry.map_err(|e| SwarmError::Database(e.to_string()))?;
            let subkey = extract_subkey(key_guard.value())
                .unwrap_or_default()
                .to_vec();
            results.push((subkey, val_guard.value().to_vec()));
        }
        Ok(results)
    }

    /// Insert a raw byte value into a named tree.
    pub fn insert_raw(&self, tree_name: &str, key: &str, value: &[u8]) -> Result<(), SwarmError> {
        let k = make_key(tree_name, key);
        self.with_write_table(tree_name, |table| {
            table
                .insert(k.as_slice(), value)
                .map_err(|e| SwarmError::Database(e.to_string()))?;
            Ok(())
        })
    }

    /// Remove a key from a named tree.
    pub fn remove(&self, tree_name: &str, key: &str) -> Result<(), SwarmError> {
        let k = make_key(tree_name, key);
        self.with_write_table(tree_name, |table| {
            table
                .remove(k.as_slice())
                .map_err(|e| SwarmError::Database(e.to_string()))?;
            Ok(())
        })
    }

    /// Remove every row of a named tree that `stale` judges, judged and
    /// removed inside ONE write transaction — so a row another thread
    /// rewrote after a reader looked is judged as it is now, never removed on
    /// the older reading (`parts_checked::PartsChecked::forget_stale`). A row
    /// that does not parse as `T` is left alone. How many were removed.
    pub fn remove_json_where<T: serde::de::DeserializeOwned>(
        &self,
        tree_name: &str,
        stale: impl Fn(&str, &T) -> bool,
    ) -> Result<usize, SwarmError> {
        let start = tree_range_start(tree_name);
        let end = tree_range_end(tree_name);
        self.with_write_table(tree_name, |table| {
            let mut doomed = Vec::new();
            {
                let range = table
                    .range(start.as_slice()..end.as_slice())
                    .map_err(|e| SwarmError::Database(e.to_string()))?;
                for entry in range {
                    let (key, val) = entry.map_err(|e| SwarmError::Database(e.to_string()))?;
                    let subkey = extract_subkey(key.value())
                        .and_then(|b| std::str::from_utf8(b).ok())
                        .unwrap_or("");
                    if serde_json::from_slice::<T>(val.value()).is_ok_and(|v| stale(subkey, &v)) {
                        doomed.push(key.value().to_vec());
                    }
                }
            }
            for k in &doomed {
                table
                    .remove(k.as_slice())
                    .map_err(|e| SwarmError::Database(e.to_string()))?;
            }
            Ok(doomed.len())
        })
    }

    /// Collect every key in `table` falling within `[start, end)`.
    /// Used by mutating routines that need a snapshot of keys to remove
    /// before iterating mutably — redb forbids `remove` during an open
    /// range iterator. Shared between `clear_tree` and `replace_tree`.
    fn collect_tree_keys(
        table: &redb::Table<'_, &'static [u8], &'static [u8]>,
        start: &[u8],
        end: &[u8],
    ) -> Result<Vec<Vec<u8>>, SwarmError> {
        let range = table
            .range(start..end)
            .map_err(|e| SwarmError::Database(e.to_string()))?;
        let mut ks = Vec::new();
        for entry in range {
            let (key_guard, _) = entry.map_err(|e| SwarmError::Database(e.to_string()))?;
            ks.push(key_guard.value().to_vec());
        }
        Ok(ks)
    }

    /// Clear all entries from a named tree.
    pub fn clear_tree(&self, tree_name: &str) -> Result<(), SwarmError> {
        let start = tree_range_start(tree_name);
        let end = tree_range_end(tree_name);
        self.with_write_table(tree_name, |table| {
            let keys = Self::collect_tree_keys(table, start.as_slice(), end.as_slice())?;
            for key in &keys {
                table
                    .remove(key.as_slice())
                    .map_err(|e| SwarmError::Database(e.to_string()))?;
            }
            Ok(())
        })
    }

    /// Atomically replace every entry under `tree_name` with the given
    /// key/value pairs in a single redb write transaction. Either the
    /// whole new set lands or none of it does — readers never observe a
    /// partially-cleared tree.
    ///
    /// `peer_cache` and any other "snapshot list" persistence path
    /// should use this in preference to `clear_tree` + N `insert_raw`
    /// calls (which span N+1 transactions and can leave the tree empty
    /// or partially populated if the process is killed mid-write).
    pub fn replace_tree(
        &self,
        tree_name: &str,
        entries: &[(String, Vec<u8>)],
    ) -> Result<(), SwarmError> {
        let start = tree_range_start(tree_name);
        let end = tree_range_end(tree_name);
        self.with_write_table(tree_name, |table| {
            // Remove existing keys then insert the new set inside the
            // same transaction.
            let stale_keys = Self::collect_tree_keys(table, start.as_slice(), end.as_slice())?;
            for key in &stale_keys {
                table
                    .remove(key.as_slice())
                    .map_err(|e| SwarmError::Database(e.to_string()))?;
            }

            for (subkey, value) in entries {
                let k = make_key(tree_name, subkey);
                table
                    .insert(k.as_slice(), value.as_slice())
                    .map_err(|e| SwarmError::Database(e.to_string()))?;
            }
            Ok(())
        })
    }

    /// Persist the user's --shards range so it's restored on next startup.
    pub fn save_shard_range(&self, start: u32, end: u32) -> Result<(), SwarmError> {
        self.put_json("config", "shard_range", &(start, end))
    }

    /// Append one credit movement to the audit log, oldest evicted past the cap.
    ///
    /// **There was no audit log at all**, only the running totals. A node
    /// reported 205,170 spent and 204,880 refunded against zero requests, and
    /// nothing in the system could say what any of it was — not for the
    /// operator, not for us. The books reconciled, which proved only that the
    /// arithmetic held; `backfill_historical_refunds` attributes any unexplained
    /// gap to refunds, so reconciliation is true by construction rather than
    /// evidence of health.
    ///
    /// Bounded at `CREDIT_LOG_MAX` because this is a diagnostic, not a
    /// blockchain: enough to answer "what moved my balance in the last while",
    /// not enough to grow without limit on a busy node. Keys are zero-padded
    /// sequence numbers so lexical order is chronological order.
    pub fn append_credit_log(&self, entry: &serde_json::Value) -> Result<(), SwarmError> {
        /// Roughly a day of movement on a busy node, and a whole history on a
        /// quiet one.
        const CREDIT_LOG_MAX: usize = 500;

        let next: u64 = self
            .get_json::<u64>("credit_log", "seq")
            .ok()
            .flatten()
            .unwrap_or(0)
            .wrapping_add(1);
        self.put_json("credit_log", &format!("e{next:020}"), entry)?;
        self.put_json("credit_log", "seq", &next)?;
        // Evict from the front once past the cap. `seq` is not an entry key, so
        // it is never a candidate — hence the `e` prefix on entries.
        if next as usize > CREDIT_LOG_MAX {
            let drop_upto = next - CREDIT_LOG_MAX as u64;
            for i in (drop_upto.saturating_sub(16))..=drop_upto {
                let _ = self.remove("credit_log", &format!("e{i:020}"));
            }
        }
        Ok(())
    }

    /// The credit audit log, oldest first.
    pub fn credit_log(&self) -> Vec<serde_json::Value> {
        let mut out: Vec<serde_json::Value> = self
            .iter_json::<serde_json::Value>("credit_log")
            .unwrap_or_default()
            .into_iter()
            // `seq` deserializes as a bare number; entries are objects.
            .filter(|v| v.is_object())
            .collect();
        out.sort_by_key(|v| v.get("seq").and_then(|s| s.as_u64()).unwrap_or(0));
        out
    }

    /// Forget any persisted shard range, so the node claims every shard again.
    ///
    /// Without this there was no way back: `--shards 0-1` saves the range, and
    /// omitting the flag *restores* it, so a node told once to hold half a model
    /// held half of it for good. Reached via `--shards all`.
    pub fn clear_shard_range(&self) -> Result<(), SwarmError> {
        self.remove("config", "shard_range")
    }

    /// Load a previously persisted shard range, if any.
    pub fn load_shard_range(&self) -> Result<Option<(u32, u32)>, SwarmError> {
        self.get_json("config", "shard_range")
    }

    /// Check integrity of critical trees.
    ///
    /// Scans manifests, credits, identity, and nicknames trees.
    /// For each tree: iterates entries, attempts JSON deserialization.
    /// Logs warnings for any corrupt entries.
    pub fn check_integrity(&self) -> IntegrityReport {
        let mut trees = HashMap::new();
        let mut total_corrupt = 0;

        for &tree_name in CRITICAL_TREES {
            let entries = match self.iter_raw(tree_name) {
                Ok(e) => e,
                Err(e) => {
                    tracing::warn!(tree = tree_name, error = %e, "Failed to read tree during integrity check");
                    trees.insert(
                        tree_name.to_string(),
                        TreeStatus {
                            total_entries: 0,
                            valid_entries: 0,
                            corrupt_entries: 0,
                        },
                    );
                    continue;
                }
            };

            let mut total = 0;
            let mut valid = 0;
            let mut corrupt = 0;

            for (key_bytes, value) in &entries {
                total += 1;
                if validate_strict(tree_name, value) {
                    valid += 1;
                } else {
                    corrupt += 1;
                    let key_str = std::str::from_utf8(key_bytes).unwrap_or("<non-utf8>");
                    tracing::warn!(
                        tree = tree_name,
                        key = key_str,
                        "Corrupt entry detected during integrity check"
                    );
                }
            }

            total_corrupt += corrupt;
            trees.insert(
                tree_name.to_string(),
                TreeStatus {
                    total_entries: total,
                    valid_entries: valid,
                    corrupt_entries: corrupt,
                },
            );
        }

        if total_corrupt > 0 {
            tracing::warn!(
                total_corrupt,
                "Database integrity check found corrupt entries"
            );
        } else {
            tracing::info!("Database integrity check passed");
        }

        IntegrityReport {
            trees,
            total_corrupt,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// #314: a commit waits for the disk; the task its worker had just woken
    /// must not wait with it. The commit here waits for a write lock held on
    /// another thread for 400 ms, as a commit waits for a busy disk. Without
    /// `block_in_place` the woken task sat in that worker's LIFO slot, which
    /// no other worker may steal, for the whole 400 ms.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn a_commit_does_not_hold_the_task_its_worker_just_woke() {
        use std::time::{Duration, Instant};
        let db = Database::open_temp().unwrap();
        let (held_tx, held_rx) = std::sync::mpsc::channel();
        let holder = {
            let db = db.clone();
            std::thread::spawn(move || {
                let txn = db.inner.begin_write().unwrap();
                held_tx.send(()).unwrap();
                std::thread::sleep(Duration::from_millis(400));
                drop(txn);
            })
        };
        held_rx.recv().unwrap();

        let (wake_tx, wake_rx) = tokio::sync::oneshot::channel::<Instant>();
        let woken = tokio::spawn(async move { wake_rx.await.unwrap().elapsed() });
        tokio::time::sleep(Duration::from_millis(50)).await; // `woken` is waiting
        let committer = {
            let db = db.clone();
            tokio::spawn(async move {
                // Wakes `woken` into this worker's LIFO slot, then commits.
                wake_tx.send(Instant::now()).unwrap();
                db.put_json("t", "k", &1u32).unwrap();
            })
        };
        let waited = woken.await.unwrap();
        committer.await.unwrap();
        holder.join().unwrap();
        assert!(
            waited < Duration::from_millis(200),
            "a task woken just before another task's commit waited {waited:?} for it"
        );
    }

    /// A second start on a folder a running node holds says so in the user's
    /// words, naming the folder — not redb's "Cannot acquire lock" (#538 (3)).
    #[test]
    fn a_folder_another_node_holds_is_named_as_already_running() {
        let dir = tempfile::tempdir().unwrap();
        let _running = Database::open(dir.path()).unwrap();
        let Err(SwarmError::Database(why)) = Database::open(dir.path()) else {
            panic!("a second open of a held database must fail");
        };
        assert!(why.starts_with("SwarmLLM is already running"), "{why}");
        assert!(why.contains(&dir.path().display().to_string()), "{why}");
        // What a harness greps for a second daemon (gotchas #497, #1005).
        assert!(why.contains("Cannot acquire lock"), "{why}");
        // Told apart by its kind, never its message: only this failure is a
        // second launch (`cli::run::second_start`).
        assert!(matches!(
            Database::open_for_a_start(dir.path()),
            Err(OpenFailure::HeldByAnother(_))
        ));
    }

    /// Any other failure to open is NOT a folder another node holds: a start
    /// that met it must say so, never open a browser and exit 0 (security
    /// review, 2026-12-06).
    #[test]
    fn a_database_that_cannot_be_read_is_not_a_second_launch() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("db.redb"), b"not a redb file at all").unwrap();
        assert!(matches!(
            Database::open_for_a_start(dir.path()),
            Err(OpenFailure::Other(_))
        ));
    }

    #[test]
    fn put_and_get_json() {
        let db = Database::open_temp().unwrap();

        db.put_json("test_tree", "key1", &serde_json::json!({"hello": "world"}))
            .unwrap();

        let val: Option<serde_json::Value> = db.get_json("test_tree", "key1").unwrap();
        assert_eq!(val.unwrap()["hello"], "world");
    }

    #[test]
    fn many_rows_are_one_commit_and_none_are_no_commit() {
        use std::sync::atomic::{AtomicUsize, Ordering};
        let db = Database::open_temp().unwrap();
        let commits = Arc::new(AtomicUsize::new(0));
        let counted = commits.clone();
        db.on_commit(Some(Box::new(move || {
            counted.fetch_add(1, Ordering::SeqCst);
        })));

        let rows: Vec<(String, u32)> = (0..25).map(|i| (format!("k{i}"), i)).collect();
        db.put_json_many("batch", rows.iter().map(|(k, v)| (k.as_str(), v)))
            .unwrap();
        db.put_json_many::<u32>("batch", std::iter::empty())
            .unwrap();
        db.on_commit(None);

        assert_eq!(commits.load(Ordering::SeqCst), 1);
        for (k, v) in &rows {
            assert_eq!(db.get_json::<u32>("batch", k).unwrap(), Some(*v));
        }
    }

    #[test]
    fn get_missing_key_returns_none() {
        let db = Database::open_temp().unwrap();

        let val: Option<serde_json::Value> = db.get_json("test_tree", "missing").unwrap();
        assert!(val.is_none());
    }

    #[test]
    fn integrity_check_empty_trees() {
        let db = Database::open_temp().unwrap();
        let report = db.check_integrity();
        assert_eq!(report.total_corrupt, 0);
        for tree_name in CRITICAL_TREES {
            let status = report.trees.get(*tree_name).unwrap();
            assert_eq!(status.total_entries, 0);
            assert_eq!(status.valid_entries, 0);
            assert_eq!(status.corrupt_entries, 0);
        }
    }

    /// Build a minimal but type-valid ModelManifest for integrity-check tests.
    fn test_model_manifest_json() -> Vec<u8> {
        use swarmllm_types::{ModelArchitecture, ModelId, ModelManifest, NodeId, Quantization};
        let m = ModelManifest {
            id: ModelId("test".into()),
            name: "test".into(),
            architecture: ModelArchitecture::Llama,
            num_layers: 1,
            num_params_billions: 0.001,
            quantization: Quantization::Q4KM,
            total_size_bytes: 0,
            shard_count: 0,
            shards: vec![],
            tokenizer_hash: [0u8; 32],
            manifest_hash: [0u8; 32],
            publisher: NodeId([0u8; 32]),
            publish_date: chrono::Utc::now(),
            license: "MIT".into(),
            mmproj: None,
            context_length: None,
            header: None,
        };
        serde_json::to_vec(&m).expect("serialise ModelManifest")
    }

    fn test_credit_balance_json() -> Vec<u8> {
        use swarmllm_types::{CreditBalance, NodeId};
        let cb = CreditBalance {
            node_id: NodeId([0u8; 32]),
            balance: 100,
            lifetime_earned: 0,
            lifetime_spent: 0,
            lifetime_refunded: 0,
            last_updated: chrono::Utc::now(),
        };
        serde_json::to_vec(&cb).expect("serialise CreditBalance")
    }

    #[test]
    fn integrity_check_valid_entries() {
        let db = Database::open_temp().unwrap();
        db.insert_raw("model_meta", "model1", &test_model_manifest_json())
            .unwrap();
        db.insert_raw("credits", "balance", &test_credit_balance_json())
            .unwrap();

        let report = db.check_integrity();
        assert_eq!(report.total_corrupt, 0);

        let model_meta = report.trees.get("model_meta").unwrap();
        assert_eq!(model_meta.total_entries, 1);
        assert_eq!(model_meta.valid_entries, 1);
        assert_eq!(model_meta.corrupt_entries, 0);
    }

    #[test]
    fn integrity_check_detects_corrupt_entry() {
        let db = Database::open_temp().unwrap();
        // Insert a type-valid manifest entry
        db.insert_raw("model_meta", "good", &test_model_manifest_json())
            .unwrap();
        // Insert raw invalid bytes directly
        db.insert_raw("model_meta", "corrupt_key", b"not valid json {{{")
            .unwrap();

        let report = db.check_integrity();
        assert_eq!(report.total_corrupt, 1);

        let model_meta = report.trees.get("model_meta").unwrap();
        assert_eq!(model_meta.total_entries, 2);
        assert_eq!(model_meta.valid_entries, 1);
        assert_eq!(model_meta.corrupt_entries, 1);
    }

    /// R138 — `validate_strict` enforces per-tree type contracts, so a
    /// type-mismatched JSON payload that previously passed the JSON-only
    /// integrity check is now reported as corrupt. This is the R105
    /// concern in concrete form: a bool payload landing in `pool_state`
    /// (whose contract is `PoolState`) used to be counted as healthy.
    #[test]
    fn integrity_check_strict_rejects_type_mismatch() {
        let db = Database::open_temp().unwrap();
        // Valid JSON shape, but NOT a PoolState — mirrors the legacy
        // pre-R138 private_mode bool collision that R105 flagged.
        db.put_json("pool_state", "some_pool_id", &true).unwrap();
        // Valid JSON shape, but NOT a CreditBalance.
        db.put_json(
            "credits",
            "balance",
            &serde_json::json!({"random":"object"}),
        )
        .unwrap();

        let report = db.check_integrity();
        assert_eq!(report.total_corrupt, 2);
        assert_eq!(report.trees.get("pool_state").unwrap().corrupt_entries, 1);
        assert_eq!(report.trees.get("credits").unwrap().corrupt_entries, 1);
    }

    /// R138 — `pool_removal_replays` stores i64 timestamps; validator
    /// uses `serde_json::from_slice::<i64>`. A JSON object payload (which
    /// would slip past JSON-Value validation) must now be flagged.
    #[test]
    fn integrity_check_strict_rejects_non_i64_in_replays() {
        let db = Database::open_temp().unwrap();
        db.put_json("pool_removal_replays", "key1", &1_700_000_000_i64)
            .unwrap();
        // Wrong type: object instead of bare i64.
        db.put_json("pool_removal_replays", "key2", &serde_json::json!({"ts":1}))
            .unwrap();

        let report = db.check_integrity();
        let replays = report.trees.get("pool_removal_replays").unwrap();
        assert_eq!(replays.total_entries, 2);
        assert_eq!(replays.valid_entries, 1);
        assert_eq!(replays.corrupt_entries, 1);
    }

    #[test]
    fn save_and_load_shard_range() {
        let db = Database::open_temp().unwrap();
        db.save_shard_range(0, 4).unwrap();
        let loaded = db.load_shard_range().unwrap();
        assert_eq!(loaded, Some((0, 4)));
    }

    #[test]
    fn load_shard_range_returns_none_when_not_set() {
        let db = Database::open_temp().unwrap();
        let loaded = db.load_shard_range().unwrap();
        assert!(loaded.is_none());
    }

    #[test]
    fn save_shard_range_overwrites_previous() {
        let db = Database::open_temp().unwrap();
        db.save_shard_range(0, 4).unwrap();
        db.save_shard_range(5, 8).unwrap();
        let loaded = db.load_shard_range().unwrap();
        assert_eq!(loaded, Some((5, 8)));
    }

    #[test]
    fn replace_tree_swaps_contents_atomically() {
        let db = Database::open_temp().unwrap();
        let tree = "snapshot";

        // Seed initial set.
        let initial = vec![
            ("a".to_string(), b"v1".to_vec()),
            ("b".to_string(), b"v2".to_vec()),
        ];
        db.replace_tree(tree, &initial).unwrap();
        assert_eq!(db.iter_raw(tree).unwrap().len(), 2);

        // Replace with a fresh set; old keys should not survive.
        let next = vec![("c".to_string(), b"v3".to_vec())];
        db.replace_tree(tree, &next).unwrap();
        let entries = db.iter_raw(tree).unwrap();
        assert_eq!(entries.len(), 1);
        let (_, v) = &entries[0];
        assert_eq!(v.as_slice(), b"v3");
    }

    #[test]
    fn replace_tree_with_empty_clears() {
        let db = Database::open_temp().unwrap();
        let tree = "snapshot";
        db.replace_tree(
            tree,
            &[
                ("a".to_string(), b"v1".to_vec()),
                ("b".to_string(), b"v2".to_vec()),
            ],
        )
        .unwrap();
        assert_eq!(db.iter_raw(tree).unwrap().len(), 2);

        db.replace_tree(tree, &[]).unwrap();
        assert!(db.iter_raw(tree).unwrap().is_empty());
    }

    #[test]
    fn iter_raw_roundtrip() {
        let db = Database::open_temp().unwrap();
        db.insert_raw("raw_tree", "key1", b"value1").unwrap();
        db.insert_raw("raw_tree", "key2", b"value2").unwrap();

        let entries = db.iter_raw("raw_tree").unwrap();
        assert_eq!(entries.len(), 2);
    }

    #[test]
    fn clear_tree_removes_all() {
        let db = Database::open_temp().unwrap();
        db.put_json("to_clear", "a", &1).unwrap();
        db.put_json("to_clear", "b", &2).unwrap();
        db.put_json("other", "c", &3).unwrap();

        db.clear_tree("to_clear").unwrap();

        let cleared: Vec<serde_json::Value> = db.iter_json("to_clear").unwrap();
        assert!(cleared.is_empty());

        // Other tree should be unaffected
        let other: Option<serde_json::Value> = db.get_json("other", "c").unwrap();
        assert!(other.is_some());
    }

    #[test]
    fn open_on_disk() {
        let dir = tempfile::tempdir().unwrap();
        let db = Database::open(dir.path()).unwrap();
        db.put_json("test", "k", &42u32).unwrap();
        drop(db);

        // Reopen and verify data persists
        let db2 = Database::open(dir.path()).unwrap();
        let val: Option<u32> = db2.get_json("test", "k").unwrap();
        assert_eq!(val, Some(42));
    }
}
