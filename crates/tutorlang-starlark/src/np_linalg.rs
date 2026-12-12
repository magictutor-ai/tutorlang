use anyhow::{Result, bail};
use nalgebra::DMatrix;
use ndarray::{ArrayD, IxDyn};

fn to_dmatrix(a: &ArrayD<f64>, op: &str) -> Result<DMatrix<f64>> {
    if a.ndim() != 2 {
        bail!("{op}: 需要 2D 矩阵，当前形状 {:?}", a.shape());
    }
    let (m, n) = (a.shape()[0], a.shape()[1]);
    let mut flat = Vec::with_capacity(m * n);
    for i in 0..m {
        for j in 0..n {
            flat.push(a[[i, j]]);
        }
    }
    Ok(DMatrix::from_row_slice(m, n, &flat))
}

fn from_dmatrix(mat: &DMatrix<f64>) -> ArrayD<f64> {
    let (m, n) = (mat.nrows(), mat.ncols());
    let mut out = ArrayD::zeros(IxDyn(&[m, n]));
    for i in 0..m {
        for j in 0..n {
            out[[i, j]] = mat[(i, j)];
        }
    }
    out
}

/// 将 `m × k`（`k < m`）列正交矩阵通过修正 Gram-Schmidt 补全为 `m × m` 正交方阵。
fn complete_orthonormal_columns(q_thin: &DMatrix<f64>) -> DMatrix<f64> {
    let (m, k) = (q_thin.nrows(), q_thin.ncols());
    if k >= m {
        return q_thin.clone();
    }
    let mut cols: Vec<Vec<f64>> = (0..k)
        .map(|j| (0..m).map(|i| q_thin[(i, j)]).collect())
        .collect();
    for cand in 0..m {
        if cols.len() == m {
            break;
        }
        let mut v = vec![0.0; m];
        v[cand] = 1.0;
        for c in &cols {
            let dot: f64 = v.iter().zip(c.iter()).map(|(a, b)| a * b).sum();
            for (vi, &ci) in v.iter_mut().zip(c.iter()) {
                *vi -= dot * ci;
            }
        }
        let norm = v.iter().map(|x| x * x).sum::<f64>().sqrt();
        if norm > 1e-10 {
            for vi in &mut v {
                *vi /= norm;
            }
            cols.push(v);
        }
    }
    DMatrix::from_fn(m, m, |i, j| cols[j][i])
}

/// 向量 / 矩阵点积（对齐 NumPy `np.dot`：标量乘、1D 内积、2D 矩阵乘、2D×1D / 1D×2D）。
pub fn np_dot(a: &ArrayD<f64>, b: &ArrayD<f64>) -> Result<ArrayD<f64>> {
    match (a.ndim(), b.ndim()) {
        (0, _) => Ok(b * a[IxDyn(&[])]),
        (_, 0) => Ok(a * b[IxDyn(&[])]),
        (1, 1) => {
            if a.len() != b.len() {
                bail!("dot: 1D 长度不匹配 ({} vs {})", a.len(), b.len());
            }
            let s: f64 = a.iter().zip(b.iter()).map(|(x, y)| x * y).sum();
            Ok(ArrayD::from_elem(IxDyn(&[]), s))
        }
        (2, 2) => {
            let (m, k1) = (a.shape()[0], a.shape()[1]);
            let (k2, n) = (b.shape()[0], b.shape()[1]);
            if k1 != k2 {
                bail!("dot: 矩阵维度不匹配 ({m}x{k1} vs {k2}x{n})");
            }
            let ma = to_dmatrix(a, "dot")?;
            let mb = to_dmatrix(b, "dot")?;
            Ok(from_dmatrix(&(ma * mb)))
        }
        (2, 1) => {
            let (m, k1) = (a.shape()[0], a.shape()[1]);
            if k1 != b.len() {
                bail!("dot: 矩阵与向量维度不匹配 ({m}x{k1} vs {})", b.len());
            }
            let mut out = ArrayD::zeros(IxDyn(&[m]));
            for i in 0..m {
                let mut s = 0.0;
                for k in 0..k1 {
                    s += a[[i, k]] * b[[k]];
                }
                out[[i]] = s;
            }
            Ok(out)
        }
        (1, 2) => {
            let (k2, n) = (b.shape()[0], b.shape()[1]);
            if a.len() != k2 {
                bail!("dot: 向量与矩阵维度不匹配 ({} vs {k2}x{n})", a.len());
            }
            let mut out = ArrayD::zeros(IxDyn(&[n]));
            for j in 0..n {
                let mut s = 0.0;
                for k in 0..k2 {
                    s += a[[k]] * b[[k, j]];
                }
                out[[j]] = s;
            }
            Ok(out)
        }
        (da, db) => bail!("dot: 暂不支持 {da}D 与 {db}D 组合"),
    }
}

/// 矩阵乘法（对齐 NumPy `np.matmul`，拒绝 0D 标量）。
pub fn np_matmul(a: &ArrayD<f64>, b: &ArrayD<f64>) -> Result<ArrayD<f64>> {
    if a.ndim() == 0 || b.ndim() == 0 {
        bail!("matmul: 不接受 0D 标量输入");
    }
    np_dot(a, b)
}

/// 2D / 3D 叉积（对齐 NumPy `np.cross`）。
pub fn np_cross(a: &ArrayD<f64>, b: &ArrayD<f64>) -> Result<ArrayD<f64>> {
    if a.ndim() != 1 || b.ndim() != 1 {
        bail!(
            "cross: 仅支持 1D 向量输入（当前 {}D 与 {}D）",
            a.ndim(),
            b.ndim()
        );
    }
    match (a.len(), b.len()) {
        (3, 3) => {
            let out = vec![
                a[[1]] * b[[2]] - a[[2]] * b[[1]],
                a[[2]] * b[[0]] - a[[0]] * b[[2]],
                a[[0]] * b[[1]] - a[[1]] * b[[0]],
            ];
            Ok(ArrayD::from_shape_vec(IxDyn(&[3]), out)?)
        }
        (2, 2) => {
            let z = a[[0]] * b[[1]] - a[[1]] * b[[0]];
            Ok(ArrayD::from_elem(IxDyn(&[]), z))
        }
        (la, lb) => bail!("cross: 仅支持长度为 2 或 3 的向量（当前 {la} 与 {lb}）"),
    }
}

/// 外积（对齐 `np.outer`，展平后计算 `a[i] * b[j]`）。
pub fn np_outer(a: &ArrayD<f64>, b: &ArrayD<f64>) -> ArrayD<f64> {
    let fa: Vec<f64> = a.iter().copied().collect();
    let fb: Vec<f64> = b.iter().copied().collect();
    let mut out = ArrayD::zeros(IxDyn(&[fa.len(), fb.len()]));
    for (i, &x) in fa.iter().enumerate() {
        for (j, &y) in fb.iter().enumerate() {
            out[[i, j]] = x * y;
        }
    }
    out
}

/// 矩阵主/偏移对角线（对齐 `np.diagonal`）。
pub fn np_diagonal(a: &ArrayD<f64>, offset: i32) -> Result<ArrayD<f64>> {
    if a.ndim() != 2 {
        bail!("diagonal: 需要 2D 矩阵，当前形状 {:?}", a.shape());
    }
    let (m, n) = (a.shape()[0] as i32, a.shape()[1] as i32);
    let mut vals = Vec::new();
    for i in 0..m {
        let j = i + offset;
        if j >= 0 && j < n {
            vals.push(a[[i as usize, j as usize]]);
        }
    }
    Ok(ArrayD::from_shape_vec(IxDyn(&[vals.len()]), vals)?)
}

/// 矩阵迹（对齐 `np.trace`）。
pub fn np_trace(a: &ArrayD<f64>, offset: i32) -> Result<f64> {
    let diag = np_diagonal(a, offset)?;
    Ok(diag.iter().sum())
}

/// 向量 / 矩阵范数（对齐 NumPy `np.linalg.norm`）。
pub fn linalg_norm(a: &ArrayD<f64>, ord: Option<f64>) -> Result<f64> {
    if a.is_empty() {
        return Ok(0.0);
    }
    match ord {
        None => Ok(a.iter().map(|x| x * x).sum::<f64>().sqrt()),
        Some(p) if p.is_infinite() && p.is_sign_positive() => {
            Ok(a.iter().fold(0.0_f64, |acc, &x| acc.max(x.abs())))
        }
        Some(p) if p.is_infinite() && p.is_sign_negative() => {
            Ok(a.iter().fold(f64::INFINITY, |acc, &x| acc.min(x.abs())))
        }
        Some(p) if (p - 1.0).abs() < 1e-12 => Ok(a.iter().map(|x| x.abs()).sum()),
        Some(p) if (p - 2.0).abs() < 1e-12 => Ok(a.iter().map(|x| x * x).sum::<f64>().sqrt()),
        Some(p) if p == 0.0 => Ok(a.iter().filter(|&&x| x != 0.0).count() as f64),
        Some(p) => Ok(a.iter().map(|x| x.abs().powf(p)).sum::<f64>().powf(1.0 / p)),
    }
}

/// 方阵行列式（`nalgebra::DMatrix::determinant`，对齐 `np.linalg.det`）。
pub fn linalg_det(a: &ArrayD<f64>) -> Result<f64> {
    if a.ndim() != 2 || a.shape()[0] != a.shape()[1] {
        bail!("linalg.det: 需要 2D 方阵，当前形状 {:?}", a.shape());
    }
    if a.shape()[0] == 0 {
        return Ok(1.0);
    }
    Ok(to_dmatrix(a, "linalg.det")?.determinant())
}

/// 方阵求逆（`nalgebra::DMatrix::try_inverse`，奇异矩阵返回错误，对齐 `np.linalg.inv`）。
pub fn linalg_inv(a: &ArrayD<f64>) -> Result<ArrayD<f64>> {
    if a.ndim() != 2 || a.shape()[0] != a.shape()[1] {
        bail!("linalg.inv: 需要 2D 方阵，当前形状 {:?}", a.shape());
    }
    if a.shape()[0] == 0 {
        return Ok(ArrayD::zeros(IxDyn(&[0, 0])));
    }
    let m = to_dmatrix(a, "linalg.inv")?;
    if m.determinant().abs() < 1e-14 {
        bail!("linalg.inv: 奇异矩阵不可求逆");
    }
    let inv = m
        .try_inverse()
        .ok_or_else(|| anyhow::anyhow!("linalg.inv: 奇异矩阵不可求逆"))?;
    Ok(from_dmatrix(&inv))
}

/// 求解线性方程组 `Ax = b`（`nalgebra::LU::solve`，对齐 `np.linalg.solve`）。
pub fn linalg_solve(a: &ArrayD<f64>, b: &ArrayD<f64>) -> Result<ArrayD<f64>> {
    if a.ndim() != 2 || a.shape()[0] != a.shape()[1] {
        bail!(
            "linalg.solve: 系数矩阵 A 必须是 2D 方阵，当前 {:?}",
            a.shape()
        );
    }
    let n = a.shape()[0];
    let ma = to_dmatrix(a, "linalg.solve")?;
    if n > 0 && ma.determinant().abs() < 1e-14 {
        bail!("linalg.solve: 奇异矩阵不可求解");
    }
    let lu = ma.lu();
    match b.ndim() {
        1 => {
            if b.len() != n {
                bail!("linalg.solve: b 长度 {} 与 A 维度 {n} 不匹配", b.len());
            }
            if n == 0 {
                return Ok(ArrayD::zeros(IxDyn(&[0])));
            }
            let bv = nalgebra::DVector::from_iterator(n, b.iter().copied());
            let x = lu
                .solve(&bv)
                .ok_or_else(|| anyhow::anyhow!("linalg.solve: 奇异矩阵不可求解"))?;
            Ok(ArrayD::from_shape_vec(
                IxDyn(&[n]),
                x.iter().copied().collect(),
            )?)
        }
        2 => {
            if b.shape()[0] != n {
                bail!("linalg.solve: b 行数 {} 与 A 维度 {n} 不匹配", b.shape()[0]);
            }
            let mb = to_dmatrix(b, "linalg.solve")?;
            let x = lu
                .solve(&mb)
                .ok_or_else(|| anyhow::anyhow!("linalg.solve: 奇异矩阵不可求解"))?;
            Ok(from_dmatrix(&x))
        }
        d => bail!("linalg.solve: b 必须是 1D 或 2D，当前 {d}D"),
    }
}

/// Cholesky 下三角分解 `A = L L^T`（`nalgebra::Cholesky`，对齐 `np.linalg.cholesky`）。
pub fn linalg_cholesky(a: &ArrayD<f64>) -> Result<ArrayD<f64>> {
    if a.ndim() != 2 || a.shape()[0] != a.shape()[1] {
        bail!(
            "linalg.cholesky: 需要 2D 对称正定方阵，当前 {:?}",
            a.shape()
        );
    }
    if a.shape()[0] == 0 {
        return Ok(ArrayD::zeros(IxDyn(&[0, 0])));
    }
    let m = to_dmatrix(a, "linalg.cholesky")?;
    let chol = m
        .cholesky()
        .ok_or_else(|| anyhow::anyhow!("linalg.cholesky: 矩阵不是正定矩阵"))?;
    Ok(from_dmatrix(&chol.l()))
}

/// 实对称矩阵特征分解（升序特征值 + 对应正交特征向量，对齐 `np.linalg.eigh`）。
pub fn linalg_eigh(a: &ArrayD<f64>) -> Result<(ArrayD<f64>, ArrayD<f64>)> {
    if a.ndim() != 2 || a.shape()[0] != a.shape()[1] {
        bail!("linalg.eigh: 需要 2D 对称方阵，当前 {:?}", a.shape());
    }
    let n = a.shape()[0];
    if n == 0 {
        return Ok((ArrayD::zeros(IxDyn(&[0])), ArrayD::zeros(IxDyn(&[0, 0]))));
    }
    let m = to_dmatrix(a, "linalg.eigh")?;
    let eig = m.symmetric_eigen();
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&i, &j| {
        eig.eigenvalues[i]
            .partial_cmp(&eig.eigenvalues[j])
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    let vals: Vec<f64> = order.iter().map(|&i| eig.eigenvalues[i]).collect();
    let mut vecs = ArrayD::zeros(IxDyn(&[n, n]));
    for (new_col, &old_col) in order.iter().enumerate() {
        for r in 0..n {
            vecs[[r, new_col]] = eig.eigenvectors[(r, old_col)];
        }
    }
    Ok((ArrayD::from_shape_vec(IxDyn(&[n]), vals)?, vecs))
}

/// 实对称矩阵特征值（升序，对齐 `np.linalg.eigvalsh`）。
pub fn linalg_eigvalsh(a: &ArrayD<f64>) -> Result<ArrayD<f64>> {
    let (w, _) = linalg_eigh(a)?;
    Ok(w)
}

/// QR 分解 `A = Q R`（reduced 模式，对齐 `np.linalg.qr`）。
pub fn linalg_qr(a: &ArrayD<f64>) -> Result<(ArrayD<f64>, ArrayD<f64>)> {
    let m = to_dmatrix(a, "linalg.qr")?;
    let (nrows, ncols) = (m.nrows(), m.ncols());
    let k = nrows.min(ncols);
    if k == 0 {
        return Ok((
            ArrayD::zeros(IxDyn(&[nrows, 0])),
            ArrayD::zeros(IxDyn(&[0, ncols])),
        ));
    }
    let (q, r) = m.qr().unpack();
    Ok((from_dmatrix(&q), from_dmatrix(&r)))
}

/// 奇异值分解 `A = U diag(S) V^T`（对齐 `np.linalg.svd`，支持 `full_matrices`）。
pub fn linalg_svd(
    a: &ArrayD<f64>,
    full_matrices: bool,
) -> Result<(ArrayD<f64>, ArrayD<f64>, ArrayD<f64>)> {
    let m = to_dmatrix(a, "linalg.svd")?;
    let (nrows, ncols) = (m.nrows(), m.ncols());
    let k = nrows.min(ncols);
    if k == 0 {
        let u_cols = if full_matrices { nrows } else { 0 };
        let vt_rows = if full_matrices { ncols } else { 0 };
        return Ok((
            ArrayD::zeros(IxDyn(&[nrows, u_cols])),
            ArrayD::zeros(IxDyn(&[0])),
            ArrayD::zeros(IxDyn(&[vt_rows, ncols])),
        ));
    }
    let svd = m.svd(true, true);
    let u_thin = svd
        .u
        .ok_or_else(|| anyhow::anyhow!("linalg.svd: U 计算失败"))?;
    let vt_thin = svd
        .v_t
        .ok_or_else(|| anyhow::anyhow!("linalg.svd: V^T 计算失败"))?;

    // 确保奇异值严格降序（nalgebra 默认降序，显式排序防极端退化）
    let mut order: Vec<usize> = (0..k).collect();
    order.sort_by(|&i, &j| {
        svd.singular_values[j]
            .partial_cmp(&svd.singular_values[i])
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    let s_vals: Vec<f64> = order.iter().map(|&i| svd.singular_values[i]).collect();
    let u_ord = DMatrix::from_fn(nrows, k, |r, c| u_thin[(r, order[c])]);
    let vt_ord = DMatrix::from_fn(k, ncols, |r, c| vt_thin[(order[r], c)]);

    let u_final = if full_matrices && nrows > k {
        complete_orthonormal_columns(&u_ord)
    } else {
        u_ord
    };
    let vt_final = if full_matrices && ncols > k {
        complete_orthonormal_columns(&vt_ord.transpose()).transpose()
    } else {
        vt_ord
    };

    Ok((
        from_dmatrix(&u_final),
        ArrayD::from_shape_vec(IxDyn(&[k]), s_vals)?,
        from_dmatrix(&vt_final),
    ))
}

/// Moore-Penrose 伪逆（SVD 截断，对齐 `np.linalg.pinv`）。
pub fn linalg_pinv(a: &ArrayD<f64>, rcond: Option<f64>) -> Result<ArrayD<f64>> {
    let m = to_dmatrix(a, "linalg.pinv")?;
    let (nrows, ncols) = (m.nrows(), m.ncols());
    if nrows == 0 || ncols == 0 {
        return Ok(ArrayD::zeros(IxDyn(&[ncols, nrows])));
    }
    let svd = m.svd(true, true);
    let s_max = svd.singular_values.iter().copied().fold(0.0_f64, f64::max);
    let cutoff = rcond.unwrap_or(1e-15) * s_max;
    let pinv = svd
        .pseudo_inverse(cutoff)
        .map_err(|e| anyhow::anyhow!("linalg.pinv: {e}"))?;
    Ok(from_dmatrix(&pinv))
}

/// 最小二乘多项式拟合（基于 `nalgebra` SVD 求解 Vandermonde 方程，系数按降幂排列，对齐 `np.polyfit`）。
pub fn np_polyfit(x: &ArrayD<f64>, y: &ArrayD<f64>, deg: usize) -> Result<ArrayD<f64>> {
    if x.ndim() != 1 || y.ndim() != 1 || x.len() != y.len() {
        bail!("polyfit: x 与 y 必须是等长 1D 数组");
    }
    let m = x.len();
    if m == 0 {
        bail!("polyfit: 输入样本不能为空");
    }
    let cols = deg + 1;
    let vand = DMatrix::from_fn(m, cols, |i, j| x[[i]].powi((deg - j) as i32));
    let yv = nalgebra::DVector::from_iterator(m, y.iter().copied());
    let svd = vand.svd(true, true);
    let s_max = svd.singular_values.iter().copied().fold(0.0_f64, f64::max);
    let eps = (m as f64) * f64::EPSILON * s_max;
    let coeffs = svd
        .solve(&yv, eps)
        .map_err(|e| anyhow::anyhow!("polyfit: 最小二乘求解失败: {e}"))?;
    Ok(ArrayD::from_shape_vec(
        IxDyn(&[cols]),
        coeffs.iter().copied().collect(),
    )?)
}
