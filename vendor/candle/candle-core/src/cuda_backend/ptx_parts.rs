//! SwarmLLM addition: one card kernel out of a PTX module, as a module of its own.
//!
//! `cuModuleLoadData` compiles EVERY kernel of the module it is given, and
//! keeps the machine code in the driver's cache under the PTX's own text. So
//! on a computer that has not run this build before (a new install, and any
//! release that changed a kernel) the first launch out of `quantized.ptx`
//! waited for all 264 of its kernels, 9.0 s on an RTX 3070, where a model
//! uses about six of them: 0.19 s. `binary.ptx` took 5.5 s for its two or
//! three. A release that changes one kernel changes the text of the whole
//! module, and all of it was compiled again.
//!
//! Prior art: CUDA's own lazy loading (`CUDA_MODULE_LOADING=LAZY`, the default
//! since 12.2) defers the LOADING of a kernel, not a PTX module's compiling:
//! measured, a module of PTX costs the same either way. nvcc's way is
//! `-fdevice-code-split`/one file per kernel at build time; a module already
//! built is taken apart here instead, so candle's build stays as it is.
//!
//! What a kernel needs is its own text, the three directives at the top, and
//! the tables and functions it names, followed until nothing new is named.
//! Whatever this reader does not know makes it answer `None`, and the module
//! is loaded whole, as before.

use std::collections::HashMap;
use std::ops::Range;

/// Where the parts of one module lie in its text.
pub(crate) struct Parts {
    head: Vec<Range<usize>>,
    /// Tables, functions and declarations, in the order of the file (PTX wants
    /// a name declared before it is used), each with the names it may go by.
    shared: Vec<(Vec<Range<usize>>, Range<usize>)>,
    kernels: HashMap<String, Range<usize>>,
}

fn is_word(b: u8) -> bool {
    b.is_ascii_alphanumeric() || matches!(b, b'_' | b'$' | b'%' | b'.')
}

/// The names in a stretch of PTX: words that are no directive (`.b32`), no
/// register (`%r1`) and no number.
fn names(ptx: &str, within: Range<usize>) -> impl Iterator<Item = Range<usize>> + '_ {
    let bytes = ptx.as_bytes();
    let mut at = within.start;
    std::iter::from_fn(move || {
        while at < within.end {
            if !is_word(bytes[at]) {
                at += 1;
                continue;
            }
            let start = at;
            while at < within.end && is_word(bytes[at]) {
                at += 1;
            }
            if matches!(bytes[start], b'a'..=b'z' | b'A'..=b'Z' | b'_' | b'$') {
                return Some(start..at);
            }
        }
        None
    })
}

/// The end of the line or comment that starts at `at`.
fn after_line(bytes: &[u8], at: usize) -> usize {
    let rest = &bytes[at..];
    at + rest.iter().position(|&b| b == b'\n').unwrap_or(rest.len())
}

impl Parts {
    pub(crate) fn read(ptx: &str) -> Option<Self> {
        let bytes = ptx.as_bytes();
        let mut parts = Self {
            head: Vec::new(),
            shared: Vec::new(),
            kernels: HashMap::new(),
        };
        let mut at = 0;
        while at < bytes.len() {
            let rest = &ptx.as_bytes()[at..];
            if rest[0].is_ascii_whitespace() {
                at += 1;
            } else if rest.starts_with(b"//") {
                at = after_line(bytes, at);
            } else if [&b".version"[..], b".target", b".address_size"]
                .iter()
                .any(|d| rest.starts_with(d))
            {
                let end = after_line(bytes, at);
                parts.head.push(at..end);
                at = end;
            } else {
                let statement = statement(bytes, at)?;
                at = statement.end;
                parts.file(ptx, statement)?;
            }
        }
        (parts.head.len() == 3 && !parts.kernels.is_empty()).then_some(parts)
    }

    /// Puts one statement where it belongs. `None`: a kind this does not know.
    fn file(&mut self, ptx: &str, statement: Range<usize>) -> Option<()> {
        let text = &ptx[statement.clone()];
        let heading = text.find(['{', '=', ';']).unwrap_or(text.len());
        let heading = statement.start..statement.start + heading;
        let directives: Vec<&str> = ptx[heading.clone()]
            .split(|c: char| !(c.is_ascii_alphanumeric() || matches!(c, '_' | '.')))
            .filter(|w| w.starts_with('.'))
            .collect();
        let is = |d: &str| directives.contains(&d);
        if is(".entry") {
            let name = names(ptx, heading).next()?;
            self.kernels.insert(ptx[name].to_string(), statement);
        } else if is(".func") || is(".global") || is(".const") || is(".shared") {
            self.shared.push((names(ptx, heading).collect(), statement));
        } else {
            return None;
        }
        Some(())
    }

    /// The module that holds `kernel` alone; `None` where there is no such
    /// kernel. `ptx` is the text these parts were read from.
    pub(crate) fn alone(&self, ptx: &str, kernel: &str) -> Option<String> {
        let kernel = self.kernels.get(kernel)?.clone();
        let mut wanted = vec![false; self.shared.len()];
        if !self.shared.is_empty() {
            let mut by_name: HashMap<&str, Vec<usize>> = HashMap::new();
            for (i, (names, _)) in self.shared.iter().enumerate() {
                for name in names {
                    by_name.entry(&ptx[name.clone()]).or_default().push(i);
                }
            }
            let mut unread = vec![kernel.clone()];
            while let Some(text) = unread.pop() {
                for name in names(ptx, text) {
                    for &i in by_name.get(&ptx[name]).into_iter().flatten() {
                        if !std::mem::replace(&mut wanted[i], true) {
                            unread.push(self.shared[i].1.clone());
                        }
                    }
                }
            }
        }
        let shared = self.shared.iter().zip(wanted);
        let shared = shared.filter_map(|((_, text), wanted)| wanted.then(|| text.clone()));
        let mut alone = String::new();
        for text in self.head.iter().cloned().chain(shared).chain([kernel]) {
            alone.push_str(&ptx[text]);
            alone.push('\n');
        }
        Some(alone)
    }
}

/// The statement that starts at `start`: to its `;`, or to the `}` that closes
/// a body. `None` where the text ends inside it.
fn statement(bytes: &[u8], start: usize) -> Option<Range<usize>> {
    let (mut at, mut depth) = (start, 0usize);
    while at < bytes.len() {
        match bytes[at] {
            b'/' if bytes.get(at + 1) == Some(&b'/') => {
                at = after_line(bytes, at);
                continue;
            }
            // Neither is written by nvcc without `-g`; both could hide a brace.
            b'/' if bytes.get(at + 1) == Some(&b'*') => return None,
            b'"' => {
                let rest = &bytes[at + 1..];
                at += 1 + rest.iter().position(|&b| b == b'"')?;
            }
            b'{' | b'(' => depth += 1,
            b')' => depth = depth.checked_sub(1)?,
            b'}' => {
                depth = depth.checked_sub(1)?;
                if depth == 0 {
                    // A table's values end `};`, a body ends here.
                    let rest = &bytes[at + 1..];
                    let next = rest.iter().position(|b| !b.is_ascii_whitespace());
                    let table = next.filter(|&n| rest[n] == b';');
                    return Some(start..table.map_or(at + 1, |n| at + n + 2));
                }
            }
            b';' if depth == 0 => return Some(start..at + 1),
            _ => {}
        }
        at += 1;
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    const MODULE: &str = "//\n// Generated { by\n//\n.version 9.0\n.target sm_80\n.address_size 64\n
.extern .func  (.param .b32 func_retval0) vprintf\n(\n\t.param .b64 vprintf_param_0\n)\n;
.global .align 4 .b8 table[8] = {1, 2, 3};
.global .align 4 .b8 table2[8];
.extern .shared .align 4 .b8 room[];
.func  (.param .b32 func_retval0) half(\n\t.param .b32 half_param_0\n)\n{\n\tld r1, [table2]; // }\n}
.visible .entry plain(\n\t.param .u64 plain_param_0\n)\n{\n\t.reg .b32 %r<3>;\n\t{ // callseq 0\n\tret;\n\t}\n}
.weak .entry reader(\n\t.param .u64 reader_param_0\n)\n.maxntid 8\n{\n\tmov.u64 %rd1, table;\n\tmov.u64 %rd2, room;\n\tcall.uni (retval0), half, (param0);\n\t.pragma \"nounroll }\";\n}
";

    /// A kernel comes with the tables and functions it names, and those they
    /// name; the others stay behind.
    #[test]
    fn a_kernel_comes_with_what_it_names_and_nothing_else() {
        let parts = Parts::read(MODULE).unwrap();
        let plain = parts.alone(MODULE, "plain").unwrap();
        assert!(plain.starts_with(".version 9.0\n.target sm_80\n.address_size 64\n"));
        for absent in ["table", "half", "vprintf", "reader", "room"] {
            assert!(!plain.contains(absent), "{absent} in {plain}");
        }
        let reader = parts.alone(MODULE, "reader").unwrap();
        for part in [
            ".b8 table[8] = {1, 2, 3};",
            ".b8 table2[8];",
            ".extern .shared .align 4 .b8 room[];",
            "half(",
            ".maxntid 8",
            "nounroll }\";\n}",
        ] {
            assert!(reader.contains(part), "no {part} in {reader}");
        }
        assert!(!reader.contains("vprintf") && !reader.contains("plain"));
        // Declared before it is used.
        assert!(reader.find("table2[8]") < reader.find("half("));
        assert!(parts.alone(MODULE, "absent").is_none());
    }

    /// What it cannot read is left to the driver whole.
    #[test]
    fn a_module_it_does_not_know_is_not_taken_apart() {
        let odd = MODULE.replace(".global .align 4 .b8 table2[8];", ".section .debug { }");
        assert!(Parts::read(&odd).is_none());
        assert!(Parts::read(&MODULE[..MODULE.len() - 4]).is_none());
        assert!(Parts::read("").is_none());
    }

    /// Every kernel of every module candle ships is found, under its name.
    #[test]
    fn every_kernel_of_candles_modules_is_found() {
        use candle_kernels as kernels;
        for (module, at_least) in [
            (kernels::QUANTIZED, 200),
            (kernels::BINARY, 50),
            (kernels::UNARY, 50),
            (kernels::INDEXING, 10),
            (kernels::REDUCE, 5),
            (kernels::CAST, 10),
            (kernels::TERNARY, 5),
            (kernels::CONV, 5),
            (kernels::SORT, 2),
            (kernels::FILL, 2),
            (kernels::AFFINE, 2),
        ] {
            let ptx = module.ptx();
            let parts = Parts::read(ptx).expect("read");
            let written = ptx.matches(".entry ").count();
            assert_eq!(parts.kernels.len(), written);
            assert!(written >= at_least, "{written}");
            for name in parts.kernels.keys() {
                let alone = parts.alone(ptx, name).unwrap();
                assert_eq!(alone.matches(".entry ").count(), 1, "{name}");
            }
        }
    }
}
