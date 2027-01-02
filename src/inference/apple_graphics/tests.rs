use super::*;
use candle_core::quantized::repack::Kind as Layout;
use candle_core::Module;

/// What a chip does wrong, each of them something Metal can do without a word.
#[derive(Debug, Clone, Copy, PartialEq)]
enum Plant {
    Nothing,
    /// One threadgroup's tile, 32 rows by 64 outputs, keeps what was there.
    ATileLeftOut,
    /// One tile of the outputs' last, narrower column.
    TheLastTileLeftOut,
    /// The weight read one block of 256 further on.
    ABlockShifted,
    /// The command never ran: an earlier product, or whatever was there.
    NeverRan,
    /// Two rows of the answer changed places (candle #4105's wrong rows).
    TwoRowsSwapped,
    /// One output is no number, or infinite.
    NotANumber,
    Infinite,
    /// Metal said so.
    SaidSo,
    /// It had not ended in time.
    NoEnd,
}

/// Graphics of plain arithmetic, wrong in the way it is told to be.
struct Fake {
    plant: Plant,
    slip: Slip,
    /// Answers about attention it gives right before it slips.
    rights: usize,
    kept: Vec<Vec<f32>>,
    asked: Arc<std::sync::atomic::AtomicUsize>,
}

impl Multiplier for Fake {
    type Weight = Vec<f32>;

    fn weight(&self, q: &QTensor) -> Result<Vec<f32>, Fault> {
        let floats = q
            .dequantize(&Device::Cpu)
            .and_then(|t| t.flatten_all()?.to_vec1());
        floats.map_err(|e| Fault::Refused(e.to_string()))
    }

    fn multiply(
        &mut self,
        asked: &[(&Vec<f32>, Shape)],
        lhs: &[f32],
        limit: Duration,
        meanwhile: &mut dyn FnMut(),
    ) -> Result<(Vec<&[f32]>, Duration), Fault> {
        self.asked.fetch_add(1, Ordering::Relaxed);
        meanwhile();
        if self.plant == Plant::SaidSo {
            return Err(Fault::Failed("Caused GPU Hang Error".into()));
        }
        if self.plant == Plant::NoEnd {
            return Err(Fault::TooLong(limit));
        }
        self.kept.resize(asked.len(), Vec::new());
        for ((w, shape), kept) in asked.iter().zip(&mut self.kept) {
            let Shape {
                outputs,
                inputs,
                rows,
            } = *shape;
            // What an earlier product left: plausible numbers, not zeroes.
            kept.resize(rows * outputs, 0.25);
            if self.plant == Plant::NeverRan {
                continue;
            }
            let shift = if self.plant == Plant::ABlockShifted {
                256
            } else {
                0
            };
            for r in 0..rows {
                for c in 0..outputs {
                    let last = c / 64 == (outputs - 1) / 64;
                    let left_out = match self.plant {
                        Plant::ATileLeftOut => r / 32 == 1 && c / 64 == 1,
                        Plant::TheLastTileLeftOut => r / 32 == rows / 32 - 1 && last,
                        _ => false,
                    };
                    if !left_out {
                        let at = |i: usize| w[(c * inputs + i + shift) % w.len()];
                        let x = &lhs[r * inputs..(r + 1) * inputs];
                        kept[r * outputs + c] = x.iter().enumerate().map(|(i, x)| x * at(i)).sum();
                    }
                }
            }
            match self.plant {
                Plant::TwoRowsSwapped => {
                    for c in 0..outputs {
                        kept.swap(3 * outputs + c, 4 * outputs + c);
                    }
                }
                Plant::NotANumber => kept[7 * outputs + 5] = f32::NAN,
                Plant::Infinite => kept[7 * outputs + 5] = f32::INFINITY,
                _ => {}
            }
        }
        let answers = self.kept.iter().map(Vec::as_slice).collect();
        Ok((answers, Duration::from_millis(1)))
    }
}

fn numbers(seed: u64) -> impl FnMut() -> f32 {
    let mut s = seed;
    move || {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        ((s >> 40) as f32 / (1u64 << 24) as f32 - 0.5) * 2.0
    }
}

/// An `outputs x inputs` weight as a model's loader leaves it on a processor
/// that repacks — made so here whatever processor runs the test.
fn weight(outputs: usize, inputs: usize, dtype: GgmlDType, seed: u64) -> QMatMul {
    fn repacked<K: Layout>(plain: &[u8], outputs: usize, inputs: usize) -> QTensor {
        let (block, bytes) = (K::DTYPE.block_size(), K::DTYPE.type_size());
        assert_eq!(plain.len(), outputs * inputs / block * bytes);
        let blocks: Vec<K::Plain> = plain
            .chunks_exact(bytes)
            // SAFETY: a plain block is its bytes, whatever they are, read unaligned.
            .map(|b| unsafe { std::ptr::read_unaligned(b.as_ptr().cast()) })
            .collect();
        let r =
            candle_core::quantized::repack::Repacked::<K>::new(outputs, inputs / block, &blocks);
        QTensor::new(
            candle_core::quantized::QStorage::Cpu(Box::new(r)),
            (outputs, inputs),
        )
        .unwrap()
    }
    let mut r = numbers(seed);
    let floats: Vec<f32> = (0..outputs * inputs).map(|_| r() * 0.05).collect();
    let floats = Tensor::from_vec(floats, (outputs, inputs), &Device::Cpu).unwrap();
    let q = QTensor::quantize(&floats, dtype).unwrap();
    let plain = q.data().unwrap();
    let q = match dtype {
        GgmlDType::Q4K => {
            repacked::<candle_core::quantized::repack::KindQ4K>(&plain, outputs, inputs)
        }
        GgmlDType::Q6K => {
            repacked::<candle_core::quantized::repack::KindQ6K>(&plain, outputs, inputs)
        }
        GgmlDType::Ptq1_0 => {
            repacked::<candle_core::quantized::repack::KindPtq>(&plain, outputs, inputs)
        }
        GgmlDType::Q2K => {
            repacked::<candle_core::quantized::repack::KindQ2K>(&plain, outputs, inputs)
        }
        GgmlDType::Q3K => {
            repacked::<candle_core::quantized::repack::KindQ3K>(&plain, outputs, inputs)
        }
        GgmlDType::Q5K => {
            repacked::<candle_core::quantized::repack::KindQ5K>(&plain, outputs, inputs)
        }
        GgmlDType::Q8_0 => {
            repacked::<candle_core::quantized::repack::KindQ80>(&plain, outputs, inputs)
        }
        other => panic!("no {other:?} here"),
    };
    QMatMul::QTensor(Arc::new(q))
}

fn rows(n: usize, inputs: usize, seed: u64) -> Tensor {
    let mut r = numbers(seed);
    let x: Vec<f32> = (0..n * inputs).map(|_| r() * 3.0).collect();
    Tensor::from_vec(x, (1, n, inputs), &Device::Cpu).unwrap()
}

fn graphics(plant: Plant) -> (Graphics<Fake>, Arc<std::sync::atomic::AtomicUsize>) {
    graphics_that(plant, Slip::Nothing, None)
}

fn graphics_that(
    plant: Plant,
    slip: Slip,
    mark: Option<mark::Mark>,
) -> (Graphics<Fake>, Arc<std::sync::atomic::AtomicUsize>) {
    let asked = Arc::default();
    let chip = Fake {
        plant,
        slip,
        rights: 0,
        kept: Vec::new(),
        asked: Arc::clone(&asked),
    };
    (Graphics::new(chip, mark), asked)
}

fn build() -> mark::Build {
    mark::Build {
        release: "this release".into(),
        sources: "these sources".into(),
        boot: "this boot".into(),
    }
}

fn ask(g: &Graphics<Fake>, xs: &Tensor, ws: &[&QMatMul]) -> Vec<Vec<f32>> {
    let here = |xs: &Tensor| ws.iter().map(|w| w.forward(xs)).collect();
    let out = g.products(xs, ws, here).unwrap();
    out.iter()
        .zip(ws)
        .map(|(t, w)| {
            let QMatMul::QTensor(q) = w else { panic!() };
            assert_eq!(t.dims(), [1, xs.dims()[1], q.shape().dims()[0]]);
            t.flatten_all().unwrap().to_vec1().unwrap()
        })
        .collect()
}

/// A layout the chip has no kernel for keeps its weight, and those that share its rows, with the processor, silently.
#[test]
fn every_layout_of_four_rows_has_a_kernel() {
    let source = include_str!("product.metal");
    for kind in candle_core::quantized::repack::KINDS {
        let (_, name) = READ
            .iter()
            .find(|(dtype, _)| dtype == kind)
            .unwrap_or_else(|| panic!("no kernel reads {kind:?}"));
        assert!(source.contains(&format!("host_name(\"{name}\")")), "{name}");
    }
}

/// The graphics' product is taken, and is the weight's own: nearer to exact
/// arithmetic than the processor's, which rounds the activations to 8 bits.
#[test]
fn a_right_product_is_taken() {
    for (dtype, _) in READ {
        let (a, b) = (weight(132, 512, dtype, 3), weight(68, 512, dtype, 4));
        let x = rows(70, 512, 5);
        let (g, asked) = graphics(Plant::Nothing);
        let got = ask(&g, &x, &[&a, &b]);
        assert_eq!(
            asked.load(Ordering::Relaxed),
            1,
            "one command for weights that share their rows"
        );
        assert!(!g.off.load(Ordering::Relaxed));
        for (got, w) in got.iter().zip([&a, &b]) {
            let QMatMul::QTensor(q) = w else { panic!() };
            let exact = x
                .squeeze(0)
                .unwrap()
                .matmul(&q.dequantize(&Device::Cpu).unwrap().t().unwrap());
            let exact: Vec<f32> = exact.unwrap().flatten_all().unwrap().to_vec1().unwrap();
            let most = got
                .iter()
                .zip(&exact)
                .map(|(a, b)| (a - b).abs())
                .fold(0f32, f32::max);
            assert!(most < 1e-4, "{dtype:?}: off by {most}");
        }
    }
}

/// **Every fault is seen, the reply is the processor's, and the graphics are not
/// asked again.** The step this plan stops at if one is not.
#[test]
fn a_wrong_product_is_done_again_on_the_processor_and_the_graphics_are_left_alone() {
    for plant in [
        Plant::ATileLeftOut,
        Plant::TheLastTileLeftOut,
        Plant::ABlockShifted,
        Plant::NeverRan,
        Plant::TwoRowsSwapped,
        Plant::NotANumber,
        Plant::Infinite,
        Plant::SaidSo,
        Plant::NoEnd,
    ] {
        let (a, b) = (
            weight(132, 512, GgmlDType::Q4K, 3),
            weight(68, 512, GgmlDType::Q4K, 4),
        );
        let x = rows(70, 512, 5);
        let processors: Vec<Vec<f32>> = [&a, &b]
            .iter()
            .map(|w| {
                w.forward(&x)
                    .unwrap()
                    .flatten_all()
                    .unwrap()
                    .to_vec1()
                    .unwrap()
            })
            .collect();
        let (g, asked) = graphics(plant);
        assert_eq!(
            ask(&g, &x, &[&a, &b]),
            processors,
            "{plant:?}: not the processor's reply"
        );
        assert!(g.off.load(Ordering::Relaxed), "{plant:?} was not seen");
        assert_eq!(ask(&g, &x, &[&a]), processors[..1], "{plant:?}");
        assert_eq!(asked.load(Ordering::Relaxed), 1, "{plant:?}: asked again");
    }
}

/// A model that hands on a row with no number in it is no fault of the graphics: the processor answers, and they are
/// asked again.
#[test]
fn a_row_of_the_models_that_is_no_number_is_not_the_graphics_doing() {
    let w = weight(132, 512, GgmlDType::Q4K, 3);
    let whole = rows(70, 512, 5);
    let mut x: Vec<f32> = whole.flatten_all().unwrap().to_vec1().unwrap();
    x[9 * 512 + 3] = f32::NAN;
    let broken = Tensor::from_vec(x, whole.shape(), &Device::Cpu).unwrap();
    let (g, asked) = graphics(Plant::Nothing);
    ask(&g, &broken, &[&w]);
    assert_eq!(asked.load(Ordering::Relaxed), 1, "they were asked");
    assert!(!g.off.load(Ordering::Relaxed), "and are not to blame");
    ask(&g, &whole, &[&w]);
    assert_eq!(asked.load(Ordering::Relaxed), 2);

    let mut c = chunk(64);
    let [_, _, rows, _] = CHUNK;
    c.q[(3 * rows + 50) * 64] = f32::NAN;
    let (g, asked) = graphics(Plant::Nothing);
    asking(&c, None, false, |a| assert_eq!(g.attention(a), None));
    assert_eq!(asked.load(Ordering::Relaxed), 1, "they were asked");
    assert!(!g.off.load(Ordering::Relaxed), "and are not to blame");
}

/// A word's row, a weight in a layout the chip cannot read and rows that are not
/// f32 or not in one piece never reach it.
#[test]
fn what_the_graphics_cannot_do_is_not_asked_of_them() {
    let (g, asked) = graphics(Plant::Nothing);
    let w = weight(64, 512, GgmlDType::Q4K, 3);
    ask(&g, &rows(FEWEST_ROWS - 1, 512, 5), &[&w]);
    // As the file has it: no four rows together.
    let floats = rows(64, 512, 3).squeeze(0).unwrap();
    let plain = QTensor::quantize(&floats, GgmlDType::Q4K).unwrap();
    let plain = QMatMul::QTensor(Arc::new(plain));
    ask(&g, &rows(64, 512, 5), &[&w, &plain]);
    // Not in one piece: the processor's own product refuses them too, so it is
    // given a copy.
    let pieces = rows(64, 1024, 5).narrow(2, 0, 512).unwrap();
    let here = |xs: &Tensor| Ok(vec![w.forward(&xs.contiguous()?)?]);
    let out = g.products(&pieces, &[&w], here).unwrap();
    assert_eq!(out[0].dims(), [1, 64, 64]);
    assert_eq!(asked.load(Ordering::Relaxed), 0);
    // Rows that start inside a longer buffer are in one piece, and are the right ones.
    let later = rows(96, 512, 5).narrow(1, 32, 64).unwrap();
    let (got, want) = (
        ask(&g, &later, &[&w]),
        ask(&g, &later.force_contiguous().unwrap(), &[&w]),
    );
    assert_eq!(
        asked.load(Ordering::Relaxed),
        1,
        "and the second is the processor's turn"
    );
    let near = got[0]
        .iter()
        .zip(&want[0])
        .all(|(a, b)| (a - b).abs() < 0.1);
    assert!(near, "other rows were multiplied");
}

/// Both sides are timed on the prompt itself, then the faster one does the rest.
#[test]
fn the_faster_side_does_the_rest() {
    let ms = Duration::from_millis;
    for (graphics, processor, wins) in [(ms(20), ms(60), true), (ms(3), ms(2), false)] {
        let mut t = Times::default();
        let mut turns = Vec::new();
        for i in 0..2 * Times::TRIES {
            turns.push(t.graphics_next());
            // The first on each side met cold caches.
            let cold = if i < 2 { ms(500) } else { ms(0) };
            let (side, took) = if turns[i as usize] {
                (GRAPHICS, graphics)
            } else {
                (PROCESSOR, processor)
            };
            t.note(side, took + cold, 512);
        }
        assert_eq!(turns, [true, false, true, false, true, false]);
        assert_eq!(t.graphics_next(), wins);
    }
}

/// A game that began, or a Mac grown hot: which side is faster is asked again, at once where the one chosen has become
/// slow, after a while in any case.
#[test]
fn what_was_faster_once_is_asked_again() {
    let ms = Duration::from_millis;
    let known = || {
        let mut t = Times::default();
        for i in 0..2 * Times::TRIES {
            let side = i as usize % 2;
            let last = t.note(side, [ms(20), ms(60)][side], 512);
            assert_eq!(last, i + 1 == 2 * Times::TRIES);
        }
        t
    };
    let mut t = known();
    for took in [500, 500, 90, 500, 500] {
        t.note(GRAPHICS, ms(took), 512);
        assert!(t.graphics_next() && t.known.is_some(), "a few slow ones");
    }
    t.note(GRAPHICS, ms(500), 512);
    assert_eq!(t, Times::default(), "three in a row");

    let mut t = known();
    let soon = Instant::now() + Times::STANDS / 2;
    t.forget_what_is_old(soon);
    assert_eq!(t.tried, [Times::TRIES; 2]);
    t.forget_what_is_old(soon + Times::STANDS);
    assert_eq!(t, Times::default());
}

/// Both sides known, the rows are shared by them: as many to each as it does in the same time, by what it took beside the
/// other, for as long as that is faster than either alone.
#[test]
fn both_sides_share_the_rows_where_that_is_faster() {
    let ms = Duration::from_millis;
    let known = |graphics, processor| {
        let mut k = Kind::default();
        for i in 0..2 * Times::TRIES {
            let turn = k.turn(512, true, Instant::now());
            let (side, took) = match turn {
                Turn::Graphics => (GRAPHICS, graphics),
                Turn::Processor => (PROCESSOR, processor),
                Turn::Both(_) => panic!("shared after {i}, before both were known"),
            };
            k.alone.note(side, took, 512);
        }
        k
    };
    let now = Instant::now;
    // 20 ms and 34. 63 in 100 rows are 322, ten tiles.
    let mut k = known(ms(20), ms(34));
    assert_eq!(k.turn(512, true, now()), Turn::Both(320));
    assert_eq!(k.turn(512, false, now()), Turn::Graphics, "switched off");
    // The processor is the slower beside the graphics: it gets fewer.
    assert!(!k.both(ms(18), 512, 320, [ms(12), ms(17)]));
    assert_eq!(k.turn(512, true, now()), Turn::Both(352));
    assert!(!k.both(ms(14), 512, 352, [ms(14), ms(14)]));
    assert!(k.both(ms(14), 512, 352, [ms(14), ms(14)]), "the last try");
    assert_eq!(k.turn(512, true, now()), Turn::Both(352));
    // A prompt's last piece: whole tiles there, and never too few beside them.
    assert_eq!(k.turn(300, true, now()), Turn::Both(192));
    assert_eq!(k.turn(33, true, now()), Turn::Graphics);
    // Something else uses the Mac, or it grew hot: a share slower than the graphics alone is not kept, and all is asked again.
    for took in [23, 23, 19, 23, 23] {
        k.both(ms(took), 512, 352, [ms(took), ms(took)]);
        assert!(k.alone.known.is_some(), "a few slow ones");
    }
    k.both(ms(23), 512, 352, [ms(23), ms(23)]);
    assert_eq!(k, Kind::default());

    // No faster than the graphics alone, or hardly: they keep it.
    for (shared, kept) in [(110, false), (90, false), (80, true)] {
        let mut k = known(ms(100), ms(600));
        for _ in 0..Times::TRIES {
            let Turn::Both(there) = k.turn(512, true, now()) else {
                panic!("not tried")
            };
            k.both(ms(shared), 512, there, [ms(shared), ms(shared)]);
        }
        let turn = k.turn(512, true, now());
        assert_eq!(matches!(turn, Turn::Both(_)), kept, "{shared}: {turn:?}");
    }
    let mut k = known(ms(10), ms(60));
    k.both(ms(11), 512, 448, [ms(10), ms(11)]);
    // What is known is asked again after a while, sharing too.
    assert_eq!(k.turn(512, true, now() + Times::STANDS), Turn::Graphics);
    assert_eq!(k.at_once, AtOnce::default());
}

fn at_once<M: Multiplier>(g: &Graphics<M>, xs: &Tensor, ws: &[&QMatMul], there: usize) -> Done {
    let held: Vec<&QTensor> = ws
        .iter()
        .map(|w| match w {
            QMatMul::QTensor(q) => &**q,
            _ => panic!(),
        })
        .collect();
    let here = |xs: &Tensor| ws.iter().map(|w| w.forward(xs)).collect();
    let rows = xs.dims()[1];
    match g.there(xs, &held, rows, there, &here) {
        Ok(done) => done,
        Err(Asked::Graphics(fault)) => panic!("{fault}"),
        Err(_) => panic!("no product"),
    }
}

/// The processor's part panics: that goes on only once the chip has ended, which reads and writes memory of ours until then.
#[test]
fn a_panic_beside_the_chip_waits_for_it() {
    let g = graphics(Plant::Nothing).0;
    let w = weight(132, 512, GgmlDType::Q4K, 3);
    let QMatMul::QTensor(q) = &w else { panic!() };
    let here = |_: &Tensor| -> CandleResult<Vec<Tensor>> { panic!("the processor's part") };
    let asked = std::panic::AssertUnwindSafe(|| g.there(&rows(70, 512, 5), &[&**q], 70, 32, &here));
    assert!(std::panic::catch_unwind(asked).is_err());
    assert_eq!(lock(&g.chip).kept[0].len(), 32 * 132, "the chip had ended");
}

/// The graphics' rows, then the processor's own, of every weight; a wrong one among the first is seen as ever.
#[test]
fn a_product_shared_by_both_sides_is_whole() {
    for dtype in [GgmlDType::Q4K, GgmlDType::Ptq1_0] {
        let (a, b) = (weight(132, 512, dtype, 3), weight(68, 512, dtype, 4));
        let x = rows(70, 512, 5);
        let (g, asked) = graphics(Plant::Nothing);
        let done = at_once(&g, &x, &[&a, &b], 32);
        assert_eq!(asked.load(Ordering::Relaxed), 1);
        for (got, w) in done.out.iter().zip([&a, &b]) {
            let by_the_processor = w.forward(&x).unwrap();
            assert_eq!(got.dims(), by_the_processor.dims());
            let all = |t: Tensor| t.flatten_all().unwrap().to_vec1::<f32>().unwrap();
            let (got, here) = (all(got.clone()), all(by_the_processor));
            let (there, beside) = got.split_at(32 * got.len() / 70);
            assert_eq!(
                beside,
                &here[there.len()..],
                "{dtype:?}: the processor's rows"
            );
            let most = there.iter().zip(&here).map(|(a, b)| (a - b).abs());
            assert!(
                most.fold(0f32, f32::max) < 0.1,
                "{dtype:?}: the graphics' rows"
            );
        }
    }
    // A wrong one: the processor does all of it again.
    let (g, _) = graphics(Plant::TwoRowsSwapped);
    let (w, x) = (weight(132, 512, GgmlDType::Q4K, 3), rows(70, 512, 5));
    let (_, kind, _) = g.asked(&x, &[&w]).unwrap();
    let mut known = Kind::default();
    for i in 0..2 * Times::TRIES {
        known
            .alone
            .note(i as usize % 2, Duration::from_millis(1), 70);
    }
    lock(&g.times).insert(kind, known);
    let got = ask(&g, &x, &[&w]);
    assert!(g.off.load(Ordering::Relaxed), "a wrong row was taken");
    let here: Vec<f32> = w
        .forward(&x)
        .unwrap()
        .flatten_all()
        .unwrap()
        .to_vec1()
        .unwrap();
    assert_eq!(got[0], here);
}

/// The check's own line: what rounding leaves passes with room to spare, and one
/// wrong output among thousands does not.
#[test]
fn the_check_passes_rounding_and_not_one_wrong_output() {
    let q = weight(2048, 1024, GgmlDType::Q4K, 9);
    let QMatMul::QTensor(q) = &q else { panic!() };
    let checked = Checked::of(q, 2048).unwrap();
    let w: Vec<f32> = q
        .dequantize(&Device::Cpu)
        .unwrap()
        .flatten_all()
        .unwrap()
        .to_vec1()
        .unwrap();
    // Rows as a model's are: most of the size in a few places.
    let mut x: Vec<f32> = rows(1, 1024, 5).flatten_all().unwrap().to_vec1().unwrap();
    x[77] = 9_000.0;
    x[500] = -4_000.0;
    let y: Vec<f32> = (0..2048)
        .map(|c| {
            x.iter()
                .zip(&w[c * 1024..])
                .map(|(a, b)| *a as f64 * *b as f64)
                .sum::<f64>() as f32
        })
        .collect();
    let takes =
        |y: &[f32]| is_right(checked.takes(&x, y, &mut vec![MaybeUninit::uninit(); y.len()]));
    assert!(takes(&y));
    let size = (y.iter().map(|v| (*v as f64).powi(2)).sum::<f64>() / 2048.0).sqrt() as f32;
    // Rounding, twenty times the most seen on a Mac.
    let mut r = numbers(11);
    let noisy: Vec<f32> = y.iter().map(|v| v + 1e-4 * size * r()).collect();
    assert!(takes(&noisy), "rounding was taken for a fault");
    for at in [0, 1023, 2047] {
        let mut wrong = y.clone();
        wrong[at] += 0.5 * size;
        assert!(!takes(&wrong), "output {at} was wrong and passed");
    }
}

/// The chip itself: our layout read in place, whichever page it starts in, and
/// weights that share their rows done in one command.
#[cfg(target_os = "macos")]
#[test]
fn a_macs_graphics_multiply_right() {
    let chip = match metal::device(true).and_then(metal::Metal::on) {
        Ok(chip) => chip,
        Err(fault) => {
            eprintln!("skipped: {fault}");
            return;
        }
    };
    let g = Graphics::new(chip, None);
    for (seed, (dtype, _)) in (1..).zip(READ) {
        // A row that ends half way through what is one block of the larger kinds, where the kind allows it.
        let inputs = 2048 - dtype.block_size() % 256;
        // Neither a whole number of 64 outputs nor of 32 rows.
        let ws = [
            weight(1540, inputs, dtype, seed),
            weight(196, inputs, dtype, seed + 7),
        ];
        let x = rows(101, inputs, 5);
        for i in 0..3 * Times::TRIES {
            let here = |x: &Tensor| ws.iter().map(|w| w.forward(x)).collect();
            // Alone in turn, then, whatever is faster, both at once.
            let out = if i < 2 * Times::TRIES {
                g.products(&x, &[&ws[0], &ws[1]], here).unwrap()
            } else {
                let done = at_once(&g, &x, &ws.each_ref(), 64);
                assert!(!done.sides[GRAPHICS].is_zero(), "no time of the chip's own");
                eprintln!("{dtype:?}: at once {:?}, sides {:?}", done.took, done.sides);
                done.out
            };
            for (got, w) in out.iter().zip(&ws) {
                let want: Vec<f32> = w
                    .forward(&x)
                    .unwrap()
                    .flatten_all()
                    .unwrap()
                    .to_vec1()
                    .unwrap();
                let got: Vec<f32> = got.flatten_all().unwrap().to_vec1().unwrap();
                let size = (want.iter().map(|v| v * v).sum::<f32>() / want.len() as f32).sqrt();
                let most = got
                    .iter()
                    .zip(&want)
                    .map(|(a, b)| (a - b).abs())
                    .fold(0f32, f32::max);
                assert!(most < 0.1 * size, "{dtype:?}: off by {most} of {size}");
            }
        }
        assert!(
            !g.off.load(Ordering::Relaxed),
            "{dtype:?}: a product was wrong"
        );
    }
    let times = lock(&g.times);
    let tried: Vec<[u32; 2]> = times.values().map(|t| t.alone.tried).collect();
    assert_eq!(
        tried,
        [[Times::TRIES; 2]; READ.len()],
        "the graphics did not do their turns"
    );
}

// ---- a prompt's attention (`attention.rs`). Prior art: ggml-metal's `kernel_flash_attn_ext`, which checks no answer.

use super::attention::{apart, Asked as Question, Attends};
use crate::inference::attn_rows;
use crate::inference::decode_attn::{kv_planes, q8_cache_of};

/// What a chip answers wrongly about a chunk's attention.
#[derive(Debug, Clone, Copy, PartialEq)]
enum Slip {
    Nothing,
    /// One threadgroup, 32 rows of one head, never written: the mark of it is still there.
    AThreadgroupLeftOut,
    /// One threadgroup's rows are another's, plausible numbers all.
    AThreadgroupsWrongRows,
    /// The keys and values read one position further on.
    AKeyShifted,
    /// The last tile of keys left out.
    TheLastKeysLeftOut,
    /// One row of one head wrong.
    ARow,
    NotANumber,
    Infinite,
    /// No fault: each value rounded to a half, as the kernel holds it.
    ValuesAsHalves,
    SaidSo,
    NoEnd,
}

/// Row `row` of head `head` in 64-bit arithmetic, over the keys `seen` moved on by `shift`.
fn exact_row(
    a: &Question<'_>,
    head: usize,
    row: usize,
    seen: std::ops::Range<usize>,
    shift: usize,
    halves: bool,
) -> Vec<f32> {
    let bytes = attn_rows::q8_row_len(a.d);
    let values = |plane: &[u8], apart: usize, key: usize| {
        let at = head / a.a_group * apart + ((key + shift) % a.keys) * bytes;
        let mut out = vec![0f32; a.d];
        attn_rows::q8_row_values(&plane[at..at + bytes], &mut out);
        out
    };
    let q = &a.q[(head * a.rows + row) * a.d..][..a.d];
    let scores: Vec<f64> = seen
        .clone()
        .map(|j| {
            let k = values(a.k, a.k_head, j);
            let s: f64 = q.iter().zip(&k).map(|(q, k)| *q as f64 * *k as f64).sum();
            let s = s * a.scale as f64;
            a.cap.map_or(s, |c| c as f64 * (s / c as f64).tanh())
        })
        .collect();
    let mut out = vec![0f64; a.d];
    let mut whole = a.sinks.map_or(0.0, |s| (s[head] as f64).exp());
    for (j, s) in seen.zip(&scores) {
        whole += s.exp();
        for (o, v) in out.iter_mut().zip(values(a.v, a.v_head, j)) {
            let v = if halves {
                half::f16::from_f32(v).to_f32()
            } else {
                v
            };
            *o += s.exp() * v as f64;
        }
    }
    let whole = if scores.is_empty() { 1.0 } else { whole };
    out.iter().map(|o| (o / whole) as f32).collect()
}

impl Attends for Fake {
    fn attends(&self, d: usize) -> bool {
        d == 64
    }

    fn attend(&mut self, a: &Question<'_>, limit: Duration) -> Result<Vec<&[f32]>, Fault> {
        let nth = self.asked.fetch_add(1, Ordering::Relaxed);
        let slip = if nth < self.rights {
            Slip::Nothing
        } else {
            self.slip
        };
        match slip {
            Slip::SaidSo => return Err(Fault::Failed("Caused GPU Hang Error".into())),
            Slip::NoEnd => return Err(Fault::TooLong(limit)),
            _ => {}
        }
        self.kept.clear();
        for head in 0..a.heads {
            let mut answer = Vec::with_capacity(a.rows * a.d);
            for row in 0..a.rows {
                let mut seen = a.seen[row].clone();
                if slip == Slip::TheLastKeysLeftOut {
                    seen.end = seen.end.min(a.keys / 32 * 32);
                    seen.start = seen.start.min(seen.end);
                }
                let shift = usize::from(slip == Slip::AKeyShifted);
                let halves = slip == Slip::ValuesAsHalves;
                let mut out = exact_row(a, head, row, seen, shift, halves);
                let in_the_group = head == 4 && row / 32 == 1;
                match slip {
                    Slip::AThreadgroupLeftOut if in_the_group => out[row % a.d] = f32::NAN,
                    Slip::AThreadgroupsWrongRows if in_the_group => out.fill(0.25),
                    Slip::ARow if in_the_group && row == 50 => out.fill(0.25),
                    Slip::NotANumber if head == 1 && row == 7 => out[5] = f32::NAN,
                    Slip::Infinite if head == 1 && row == 7 => out[5] = f32::INFINITY,
                    _ => {}
                }
                answer.extend(out);
            }
            self.kept.push(answer);
        }
        Ok(self.kept.iter().map(Vec::as_slice).collect())
    }
}

/// A chunk of 70 rows after 20 cached keys, 6 heads over 2, in a cache with room before and behind.
struct Chunk {
    q: Vec<f32>,
    k: Tensor,
    v: Tensor,
    seen: Vec<std::ops::Range<usize>>,
    sinks: Vec<f32>,
    d: usize,
}

const CHUNK: [usize; 4] = [6, 2, 70, 90];

fn chunk(d: usize) -> Chunk {
    let [heads, kv_heads, rows, keys] = CHUNK;
    let numbers_of = |shape: (usize, usize, usize, usize), size: f32, seed| {
        let mut r = numbers(seed);
        let n = shape.0 * shape.1 * shape.2 * shape.3;
        let x: Vec<f32> = (0..n).map(|_| r() * size).collect();
        Tensor::from_vec(x, shape, &Device::Cpu).unwrap()
    };
    let cache = |size, seed| {
        let all = numbers_of((1, kv_heads, keys + 13, d), size, seed);
        q8_cache_of(&all)
            .unwrap()
            .unwrap()
            .narrow(2, 4, keys)
            .unwrap()
    };
    let q = numbers_of((1, heads, rows, d), 2.0, 3)
        .flatten_all()
        .unwrap();
    let mut seen: Vec<_> = (0..rows).map(|i| 0..keys - rows + i + 1).collect();
    seen[2] = 0..0;
    seen[40] = 30..61;
    Chunk {
        q: q.to_vec1().unwrap(),
        k: cache(3.0, 4),
        v: cache(1.0, 5),
        seen,
        sinks: (0..heads).map(|h| h as f32 - 2.0).collect(),
        d,
    }
}

/// `f` with the question `c` is, as `prefill_attn` puts it.
fn asking<R>(c: &Chunk, cap: Option<f32>, sinks: bool, f: impl FnOnce(&Question<'_>) -> R) -> R {
    let [heads, kv_heads, rows, keys] = CHUNK;
    let ((ks, kl), (vs, vl)) = (c.k.storage_and_layout(), c.v.storage_and_layout());
    let (k, v) = (kv_planes(&ks, kl).unwrap(), kv_planes(&vs, vl).unwrap());
    let scale = 1.0 / (c.d as f32).sqrt();
    let sinks = sinks.then_some(&c.sinks[..]);
    let shape = [heads, kv_heads, rows, keys, c.d];
    f(&Question::of(&c.q, shape, &k, &v, &c.seen, |_| None, scale, cap, sinks).unwrap())
}

/// A right answer is taken as it is, whatever the layer's shape adds: a cap, sinks, rows that see a part or nothing.
#[test]
fn a_right_attention_is_taken() {
    let c = chunk(64);
    for (cap, sinks) in [(None, false), (Some(5.0), false), (None, true)] {
        asking(&c, cap, sinks, |a| {
            let (g, asked) = graphics(Plant::Nothing);
            let out = g.attention(a).expect("a right answer was refused");
            let theirs = lock(&g.chip).kept.concat();
            assert_eq!(out, theirs, "not the chip's answer");
            assert_eq!(g.attention(a), None, "and then the processor's turn");
            assert_eq!(asked.load(Ordering::Relaxed), 1);
        });
    }
}

/// Values that cancel leave a small answer, with the rounding of the large ones in it: no fault.
#[test]
fn a_small_answer_of_large_values_is_not_taken_for_a_fault() {
    let mut c = chunk(64);
    // Two keys weigh alike and nearly undo each other in every row.
    let d = c.d;
    let of = |x: Vec<f32>| {
        let keys = CHUNK[3];
        let all = Tensor::from_vec(x.repeat(CHUNK[1]), (1, CHUNK[1], keys, d), &Device::Cpu);
        q8_cache_of(&all.unwrap()).unwrap().unwrap()
    };
    let keys = CHUNK[3];
    let sign = |key: usize| if key % 2 == 0 { 1.0 } else { -0.98 };
    let wave = |i: usize| 1.0 + (i % 7) as f32 / 7.0;
    c.k = of(vec![0.5; keys * d]);
    c.v = of((0..keys * d).map(|i| sign(i / d) * wave(i % d)).collect());
    c.seen = vec![0..2; CHUNK[2]];
    asking(&c, None, false, |a| {
        let (g, _) = graphics_that(Plant::Nothing, Slip::ValuesAsHalves, None);
        let out = g.attention(a).expect("rounding was taken for a fault");
        let (here, _) = a.by_the_processor(0, 0);
        let alone = apart(&out[..a.d], &here, 0.0);
        assert!(!is_right(alone), "by the answer's own size it was right");
    });
}

/// **Every fault is seen, and the chip is asked nothing more: no attention, no product.** At a kind's first answer
/// whatever is wrong; in a later one what is wrong in every row, or is no number, at once, one threadgroup alone within a
/// few, and one row alone in time.
#[test]
fn a_wrong_attention_is_left_to_the_processor_and_the_graphics_alone() {
    let c = chunk(64);
    let slips = [
        (Slip::AThreadgroupLeftOut, 1),
        (Slip::AKeyShifted, 1),
        (Slip::TheLastKeysLeftOut, 1),
        (Slip::NotANumber, 1),
        (Slip::Infinite, 1),
        (Slip::SaidSo, 1),
        (Slip::NoEnd, 1),
        (Slip::AThreadgroupsWrongRows, 8),
        (Slip::ARow, 4 * CHUNK[2]),
    ];
    let at_once = slips.map(|(slip, _)| (slip, 0, 1));
    let later = slips.map(|(slip, most)| (slip, 1, most));
    for (slip, rights, most) in at_once.into_iter().chain(later) {
        asking(&c, None, false, |a| {
            let (g, asked) = graphics_that(Plant::Nothing, slip, None);
            lock(&g.chip).rights = rights;
            let mut taken = 0;
            while g.attention(a).is_some() {
                taken += 1;
                assert!(
                    taken < rights + most,
                    "{slip:?}: {taken} answers were taken"
                );
                // The processor's turn, and slower, so that the chip is asked next.
                while !g.attention.chips_turn(a) {
                    g.attention_by_the_processor(a, Duration::from_secs(9));
                }
            }
            let so_far = asked.load(Ordering::Relaxed);
            assert_eq!(so_far, taken + 1, "{slip:?}: the last one was refused");
            assert_eq!(g.attention(a), None, "{slip:?}");
            ask(
                &g,
                &rows(64, 512, 5),
                &[&weight(64, 512, GgmlDType::Q4K, 3)],
            );
            assert_eq!(
                asked.load(Ordering::Relaxed),
                so_far,
                "{slip:?}: asked again"
            );
        });
    }
}

/// A wrong product stops the attention too, and a later worker of this build hears of either.
#[test]
fn a_fault_stops_all_they_do_and_is_left_word_of() {
    let c = chunk(64);
    for (plant, slip) in [
        (Plant::ATileLeftOut, Slip::Nothing),
        (Plant::Nothing, Slip::AKeyShifted),
    ] {
        let dir = tempfile::tempdir().unwrap();
        let open = |me| mark::Mark::open(dir.path(), build(), me, |_| false);
        let (g, asked) = graphics_that(plant, slip, Some(open(1).unwrap()));
        asking(&c, None, false, |a| {
            ask(
                &g,
                &rows(70, 512, 5),
                &[&weight(132, 512, GgmlDType::Q4K, 3)],
            );
            assert_eq!(g.attention(a), None, "{plant:?} {slip:?}");
            let so_far = asked.load(Ordering::Relaxed);
            assert_eq!(so_far, if plant == Plant::Nothing { 2 } else { 1 });
            assert!(g.off.load(Ordering::Relaxed));
        });
        let why = open(2).err().expect("no word was left");
        assert!(why.said.contains("wrongly"), "{why:?}");
    }
}

/// A prompt goes in a Mac's larger pieces once the chip was handed products of the model that reads it: not for weights
/// it does not read, not for a guesser's, not after a fault.
#[test]
fn a_larger_piece_waits_for_a_model_the_chip_reads() {
    let g = graphics(Plant::Nothing).0;
    let read = weight(132, 512, GgmlDType::Q4K, 3);
    let plain = QTensor::quantize(&rows(132, 512, 3).squeeze(0).unwrap(), GgmlDType::Q4K);
    let other = QMatMul::QTensor(Arc::new(plain.unwrap()));
    g.a_forward_begins(70);
    ask(&g, &rows(70, 512, 5), &[&other]);
    g.a_forward_is_over();
    assert!(!g.reads_prompts(), "stored as the chip does not read them");
    ask(&g, &rows(70, 512, 5), &[&read]);
    g.a_forward_is_over();
    assert!(!g.reads_prompts(), "a guesser's");
    g.a_forward_begins(70);
    ask(&g, &rows(70, 512, 5), &[&read]);
    g.a_forward_is_over();
    assert!(g.reads_prompts());
    lock(&g.chip).plant = Plant::NeverRan;
    while g.reads_prompts() {
        ask(&g, &rows(70, 512, 6), &[&read]);
    }
    assert!(g.off.load(Ordering::Relaxed));
}

/// What the node passes on of a worker's graphics, from the making of the kernels to a fault.
#[test]
fn what_they_did_is_told() {
    let dir = tempfile::tempdir().unwrap();
    let told = || mark::told(dir.path()).expect("nothing was told");
    let mark = mark::Mark::open(dir.path(), build(), 1, |_| false).unwrap();
    let are = AppleGraphics {
        macos: 15,
        ..Default::default()
    };
    let ready = || {
        assert_eq!(told().state, "compiling");
        let left = std::fs::read(dir.path().join("1.mark")).unwrap();
        assert!(left.starts_with(b"1"), "the mark is not held around it");
        Ok(graphics(Plant::Nothing).0.chip.into_inner().unwrap())
    };
    let g = Graphics::opened(Some(mark), are, ready).unwrap();
    assert_eq!(
        (told().state.as_str(), told().macos, told().products),
        ("on", 15, None)
    );
    let left = std::fs::read(dir.path().join("1.mark")).unwrap();
    assert!(left.starts_with(b"0"));

    let (w, x) = (weight(132, 512, GgmlDType::Q4K, 3), rows(70, 512, 5));
    for _ in 0..2 * Times::TRIES {
        ask(&g, &x, &[&w]);
    }
    let timed = told().products.expect("both sides were timed");
    assert_eq!((timed.rows, timed.millions), (70, 4));
    assert!(timed.graphics_us > 0 && timed.processor_us > 0);
    assert!((1..50).contains(&timed.worst_error_pct), "{timed:?}");
    assert_eq!(told().attention, None);

    let c = chunk(64);
    asking(&c, None, false, |a| {
        for _ in 0..Times::TRIES {
            assert!(g.attention(a).is_some());
            g.attention_by_the_processor(a, Duration::from_millis(40));
        }
    });
    let timed = told().attention.expect("and here");
    assert_eq!((timed.rows, timed.processor_us), (70, 40_000));

    // A prompt in two pieces, an expert's single row among them; then the reply's first word:
    // the prompt is read, and whose work that was is told, once.
    for (piece, word) in [(70, 6), (40, 7)] {
        g.a_forward_begins(piece);
        ask(&g, &rows(70, 512, word), &[&w]);
        ask(&g, &rows(1, 512, word), &[&w]);
        asking(&c, None, false, |a| {
            g.attention_by_the_processor(a, Duration::from_millis(40))
        });
        g.a_forward_is_over();
        assert_eq!(told().last_prompt, None, "the prompt is still being read");
    }
    let a_word = || {
        g.a_forward_begins(1);
        ask(&g, &rows(1, 512, 6), &[&w]);
        g.a_forward_is_over();
    };
    a_word();
    let read = told().last_prompt.expect("a prompt was read");
    let calls = read.graphics_calls + read.processor_calls + read.at_once_calls;
    assert_eq!(calls, 4, "{read:?}");
    assert!(read.processor_ms >= 80, "{read:?}");
    assert_eq!((read.tokens, read.piece), (110, 70));
    a_word();
    assert_eq!(
        told().last_prompt,
        Some(read),
        "a reply's words are no prompt"
    );
    // A guesser takes the prompt's rows in: a step as wide as a prompt's piece, of another model.
    ask(&g, &rows(70, 512, 8), &[&w]);
    g.a_forward_is_over();
    a_word();
    assert_eq!(
        told().last_prompt,
        Some(read),
        "a guesser's reading is no prompt"
    );
    assert_eq!((told().troubles, told().trouble.as_str()), (0, ""));

    lock(&g.chip).plant = Plant::NeverRan;
    lock(&g.times).clear();
    ask(&g, &x, &[&w]);
    let now = told();
    assert_eq!(
        (now.state.as_str(), now.trouble.as_str(), now.troubles),
        ("off", Fault::WRONG, 1)
    );
}

/// Kernels macOS will not compile are asked for by two workers, not by every one.
#[test]
fn kernels_that_are_refused_are_not_asked_for_for_ever() {
    let dir = tempfile::tempdir().unwrap();
    let open = |me| mark::Mark::open(dir.path(), build(), me, |_| false);
    for me in [1, 2] {
        let refused = || Err(Fault::Refused("the kernels do not compile".into()));
        let mark = open(me).expect("one refusal is not enough");
        let g = Graphics::<Fake>::opened(Some(mark), AppleGraphics::default(), refused);
        assert!(g.is_err());
        let told = mark::told(dir.path()).unwrap();
        assert_eq!(
            (told.state.as_str(), told.trouble.as_str()),
            ("off", "refused")
        );
        assert_eq!(told.troubles, me);
    }
    assert!(open(3).is_err());
}

/// What the kernel cannot read is no question: a cache in floats, a mask with a hole, a word's few rows.
#[test]
fn what_the_kernel_cannot_read_is_not_asked() {
    let c = chunk(64);
    let [heads, kv_heads, rows, keys] = CHUNK;
    let floats = Tensor::zeros(
        (1, kv_heads, keys, 64),
        candle_core::DType::F32,
        &Device::Cpu,
    )
    .unwrap();
    let ((ks, kl), (fs, fl)) = (c.k.storage_and_layout(), floats.storage_and_layout());
    let (k, f) = (kv_planes(&ks, kl).unwrap(), kv_planes(&fs, fl).unwrap());
    let mut mask = vec![0f32; keys];
    let shape = [heads, kv_heads, rows, keys, 64];
    let of = |k, mask: &[f32]| {
        Question::of(&c.q, shape, k, k, &c.seen, |_| Some(mask), 0.1, None, None).is_some()
    };
    assert!(of(&k, &mask));
    assert!(!of(&f, &mask), "a cache in floats");
    mask[11] = f32::NEG_INFINITY;
    assert!(!of(&k, &mask), "a hole in what a row sees");
    let few = [heads, kv_heads, 31, keys, 64];
    let q = &c.q[..heads * 31 * 64];
    assert!(Question::of(q, few, &k, &k, &c.seen[..31], |_| None, 0.1, None, None).is_none());
    // A width of head there is no kernel for.
    let wide = chunk(32);
    asking(&wide, None, false, |a| {
        let (g, asked) = graphics(Plant::Nothing);
        assert_eq!(g.attention(a), None);
        assert_eq!(asked.load(Ordering::Relaxed), 0);
    });
}

/// The chip itself, every width of head it has a kernel for, against 64-bit arithmetic: every row.
#[cfg(target_os = "macos")]
#[test]
fn a_macs_graphics_attend_right() {
    for d in [64, 96, 128, 256] {
        let c = chunk(d);
        for (cap, sinks) in [(None, false), (Some(5.0), false), (None, true)] {
            let g = match metal::device(true).and_then(metal::Metal::on) {
                Ok(chip) => Graphics::new(chip, None),
                Err(fault) => return eprintln!("skipped: {fault}"),
            };
            asking(&c, cap, sinks, |a| {
                let out = g.attention(a).expect("the chip's answer was refused");
                for (at, got) in out.chunks_exact(d).enumerate() {
                    let (head, row) = (at / a.rows, at % a.rows);
                    let want = exact_row(a, head, row, a.seen[row].clone(), 0, false);
                    let size = want.iter().map(|v| v * v).sum::<f32>().sqrt();
                    let off = got.iter().zip(&want).map(|(a, b)| (a - b).powi(2));
                    let off = off.sum::<f32>().sqrt();
                    assert!(
                        off <= 1e-3 * size + 1e-9,
                        "{d} wide, head {head}, row {row}: off by {off} of {size}"
                    );
                }
            });
        }
    }
}
