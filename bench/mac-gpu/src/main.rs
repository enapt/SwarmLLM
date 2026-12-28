//! What a Mac's graphics chip does with the matmul a language model is made of,
//! beside its processor: the same quantized weight, the same rows, both answers
//! compared. Run on GitHub's Macs to learn whether they can judge such work.
use candle_core::quantized::{GgmlDType, QTensor};
use candle_core::{Device, Module, Tensor};
use std::time::Instant;

fn best_ms(mut once: impl FnMut() -> candle_core::Result<()>) -> candle_core::Result<f64> {
    let (mut best, began) = (f64::MAX, Instant::now());
    for round in 0..200 {
        let t = Instant::now();
        once()?;
        best = best.min(t.elapsed().as_secs_f64() * 1e3);
        if round >= 4 && began.elapsed().as_secs_f64() > 1.5 {
            break;
        }
    }
    Ok(best)
}

fn main() -> candle_core::Result<()> {
    for c in sysinfo::Components::new_with_refreshed_list()
        .iter()
        .take(12)
    {
        println!("sensor {:?} {:?}", c.label(), c.temperature());
    }
    let cpu = Device::Cpu;
    let card = match Device::new_metal(0) {
        Ok(card) => card,
        Err(e) => {
            println!("NO METAL DEVICE: {e}");
            return Ok(());
        }
    };
    // A feed-forward weight of a 3B: 8192 x 3072.
    let (rows, cols) = (8192usize, 3072usize);
    let weight = Tensor::randn(0f32, 0.02, (rows, cols), &cpu)?;
    for dtype in [GgmlDType::Q4K, GgmlDType::Q8_0] {
        let here = QTensor::quantize(&weight, dtype)?;
        let bytes = here.storage_size_in_bytes();
        let there = QTensor::quantize_onto(&weight, dtype, &card)?;
        let here = candle_core::quantized::QMatMul::from_qtensor(here)?;
        let there = candle_core::quantized::QMatMul::from_qtensor(there)?;
        for n in [1usize, 8, 64, 512] {
            let x = Tensor::randn(0f32, 1.0, (1, n, cols), &cpu)?;
            let x_there = x.to_device(&card)?;
            let a = here.forward(&x)?.flatten_all()?.to_vec1::<f32>()?;
            let b = there
                .forward(&x_there)?
                .to_device(&cpu)?
                .flatten_all()?
                .to_vec1::<f32>()?;
            let size = a.iter().map(|v| v * v).sum::<f32>().sqrt();
            let off = a
                .iter()
                .zip(&b)
                .map(|(a, b)| (a - b) * (a - b))
                .sum::<f32>()
                .sqrt();
            let on_cpu = best_ms(|| here.forward(&x).map(|_| ()))?;
            let on_card = best_ms(|| {
                there.forward(&x_there)?;
                card.synchronize()
            })?;
            println!(
                "{dtype:?} {n:>3} rows: processor {on_cpu:8.3} ms ({:6.1} GB/s of weight), graphics {on_card:8.3} ms ({:6.1} GB/s), relative difference {:.1e}",
                bytes as f64 / on_cpu / 1e6,
                bytes as f64 / on_card / 1e6,
                off / size
            );
        }
    }
    Ok(())
}
