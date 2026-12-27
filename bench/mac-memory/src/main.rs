//! What a Mac calls available while another program holds memory: the library's
//! figure beside the one read from the kernel's page counts.
mod mac_memory;
use std::io::{BufRead, Write};

fn noise(seed: u64, words: &mut [u64], quiet: bool) {
    let mut x = seed | 1;
    for (i, w) in words.iter_mut().enumerate() {
        x ^= x << 13; x ^= x >> 7; x ^= x << 17;
        // `quiet`: three words of four alike, as much of a program's memory is.
        *w = if quiet && i % 4 != 0 { 7 } else { x };
    }
}

fn hold(quiet: bool) {
    let mut held: Vec<Vec<u64>> = Vec::new();
    for line in std::io::stdin().lock().lines() {
        let mb: usize = line.unwrap().trim().parse().unwrap();
        while held.len() * 256 < mb {
            let mut block = vec![0u64; 256 << 17];
            noise(held.len() as u64 + 1, &mut block, quiet);
            held.push(block);
        }
        println!("{}", held.iter().map(|b| b[5]).fold(0u64, u64::wrapping_add));
    }
}

fn sysctl(name: &str) -> String {
    let out = std::process::Command::new("sysctl").args(["-n", name]).output().unwrap();
    String::from_utf8_lossy(&out.stdout).trim().to_string()
}

fn say(what: &str) {
    let mut sys = sysinfo::System::new();
    sys.refresh_memory();
    let r = mac_memory::room_now(0).expect("readable");
    let mb = |b: u64| b >> 20;
    println!("{what:<34} library {:>6} | untouched {:>6} by compressing {:>6} short {:<5} | level {} pct {} swap {}",
        mb(sys.available_memory()), mb(r.untouched), mb(r.by_compressing), r.short,
        sysctl("kern.memorystatus_vm_pressure_level"), sysctl("kern.memorystatus_level"), sysctl("vm.swapusage"));
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.get(1).is_some_and(|a| a == "hold") { return hold(args[2] == "quiet"); }
    println!("total {} MB, {} {}", sysctl("hw.memsize").parse::<u64>().unwrap() >> 20, sysctl("machdep.cpu.brand_string"), sysctl("kern.osproductversion"));
    for kind in ["noise", "quiet"] {
        say(&format!("[{kind}] nothing held"));
        let mut other = std::process::Command::new(&args[0]).args(["hold", kind])
            .stdin(std::process::Stdio::piped()).stdout(std::process::Stdio::piped()).spawn().unwrap();
        let mut to = other.stdin.take().unwrap();
        let mut from = std::io::BufReader::new(other.stdout.take().unwrap());
        for mb in [1024, 2048, 3072, 4096, 5120, 6144, 7168] {
            let began = std::time::Instant::now();
            writeln!(to, "{mb}").unwrap();
            let mut line = String::new();
            from.read_line(&mut line).unwrap();
            let took = began.elapsed();
            std::thread::sleep(std::time::Duration::from_secs(2));
            say(&format!("[{kind}] another program holds {mb} ({:.1}s)", took.as_secs_f32()));
        }
        drop(to);
        other.wait().unwrap();
        std::thread::sleep(std::time::Duration::from_secs(4));
        say(&format!("[{kind}] it ended"));
    }
    // The file cache is room: a file written and read back.
    let path = std::env::temp_dir().join("mac-memory.bin");
    std::fs::write(&path, vec![1u8; 1 << 30]).unwrap();
    std::fs::read(&path).unwrap();
    say("a 1 GB file was read");
    std::fs::remove_file(&path).unwrap();
}
