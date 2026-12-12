use anyhow::{Result, bail};
use ndarray::{ArrayD, IxDyn};
use rustfft::{FftPlanner, num_complex::Complex};

/// 1D 实数快速傅里叶变换（对齐 `np.fft.rfft`，因引擎统一 `float64`，返回 `(real, imag)` 双数组）。
pub fn fft_rfft(a: &ArrayD<f64>) -> Result<(ArrayD<f64>, ArrayD<f64>)> {
    if a.ndim() != 1 {
        bail!("fft.rfft: 目前仅支持 1D 信号，当前 {}D", a.ndim());
    }
    let n = a.len();
    if n == 0 {
        bail!("fft.rfft: 输入信号不能为空");
    }
    let mut buf: Vec<Complex<f64>> = a.iter().map(|&x| Complex::new(x, 0.0)).collect();
    let mut planner = FftPlanner::<f64>::new();
    let fft = planner.plan_fft_forward(n);
    fft.process(&mut buf);

    let out_len = n / 2 + 1;
    let re: Vec<f64> = buf[..out_len].iter().map(|c| c.re).collect();
    let im: Vec<f64> = buf[..out_len].iter().map(|c| c.im).collect();
    Ok((
        ArrayD::from_shape_vec(IxDyn(&[out_len]), re)?,
        ArrayD::from_shape_vec(IxDyn(&[out_len]), im)?,
    ))
}

/// 1D 实数逆快速傅里叶变换（对齐 `np.fft.irfft`，接受 `(real, imag)` 与可选长度 `n`）。
pub fn fft_irfft(re: &ArrayD<f64>, im: &ArrayD<f64>, n_opt: Option<usize>) -> Result<ArrayD<f64>> {
    if re.ndim() != 1 || im.ndim() != 1 || re.len() != im.len() {
        bail!("fft.irfft: real 与 imag 必须是等长 1D 数组");
    }
    let m = re.len();
    if m == 0 {
        bail!("fft.irfft: 频谱数组不能为空");
    }
    let n = match n_opt {
        Some(v) if v == 0 => bail!("fft.irfft: 输出长度 n 必须 > 0"),
        Some(v) => v,
        None => {
            if m == 1 {
                bail!("fft.irfft: 长度为 1 的频谱必须显式指定 n");
            }
            2 * (m - 1)
        }
    };
    let mut buf = vec![Complex::new(0.0, 0.0); n];
    let copy_len = m.min(n / 2 + 1);
    for k in 0..copy_len {
        buf[k] = Complex::new(re[[k]], im[[k]]);
    }
    // 共轭对称重建负频率分量
    for k in 1..copy_len {
        let mirror = n - k;
        if mirror < n && mirror != k {
            buf[mirror] = buf[k].conj();
        }
    }
    let mut planner = FftPlanner::<f64>::new();
    let ifft = planner.plan_fft_inverse(n);
    ifft.process(&mut buf);

    let scale = 1.0 / n as f64;
    let out: Vec<f64> = buf.into_iter().map(|c| c.re * scale).collect();
    Ok(ArrayD::from_shape_vec(IxDyn(&[n]), out)?)
}

/// 离散傅里叶变换采样频率（对齐 `np.fft.fftfreq`）。
pub fn fft_fftfreq(n: usize, d: f64) -> Result<ArrayD<f64>> {
    if n == 0 {
        bail!("fft.fftfreq: n 必须 > 0");
    }
    let val = 1.0 / (n as f64 * d);
    let split = (n - 1) / 2 + 1;
    let mut out = Vec::with_capacity(n);
    for i in 0..split {
        out.push(i as f64 * val);
    }
    for i in split..n {
        out.push((i as isize - n as isize) as f64 * val);
    }
    Ok(ArrayD::from_shape_vec(IxDyn(&[n]), out)?)
}

/// 实数 FFT 采样频率（对齐 `np.fft.rfftfreq`）。
pub fn fft_rfftfreq(n: usize, d: f64) -> Result<ArrayD<f64>> {
    if n == 0 {
        bail!("fft.rfftfreq: n 必须 > 0");
    }
    let val = 1.0 / (n as f64 * d);
    let out_len = n / 2 + 1;
    let out: Vec<f64> = (0..out_len).map(|i| i as f64 * val).collect();
    Ok(ArrayD::from_shape_vec(IxDyn(&[out_len]), out)?)
}
