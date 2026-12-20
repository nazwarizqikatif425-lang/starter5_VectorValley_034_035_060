pub const EPS: f64 = 1e-6;

pub type Mat2 = [[f64; 2]; 2];
pub type Vec3 = [f64; 3];

/// PROGRAM 8 (Minggu 10): Periksa syarat subruang pada sampel.
///
/// `in_set` adalah aturan keanggotaan himpunan bagian dari R^3.
/// Kembalikan `true` hanya jika ketiga syarat terpenuhi pada sampel:
/// 1. vektor nol anggota himpunan,
/// 2. untuk setiap pasangan sampel yang anggota, u + v juga anggota,
/// 3. untuk setiap skalar dan sampel yang anggota, k * u juga anggota.
///
/// Sampel yang bukan anggota diabaikan. Skalar `NaN` atau ±∞ membuat hasil `false`.
/// Hasil `true` hanya berlaku untuk sampel yang diperiksa.
pub fn is_subspace_under_samples(
    in_set: impl Fn(Vec3) -> bool,
    samples: &[Vec3],
    scalars: &[f64],
) -> bool {
    // Memeriksa validitas seluruh skalar
    if scalars.iter().any(|k| !k.is_finite()) {
        return false;
    }

    // Syarat 1: himpunan harus memuat vektor nol
    if !in_set([0.0, 0.0, 0.0]) {
        return false;
    }

    // Memeriksa setiap sampel anggota himpunan
    for &u in samples {
        if !in_set(u) {
            continue;
        }

        // Syarat 2: tertutup terhadap penjumlahan
        for &v in samples {
            if !in_set(v) {
                continue;
            }

            let sum = [
                u[0] + v[0],
                u[1] + v[1],
                u[2] + v[2],
            ];

            if !in_set(sum) {
                return false;
            }
        }

        // Syarat 3: tertutup terhadap perkalian skalar
        for &k in scalars {
            let scaled = [
                k * u[0],
                k * u[1],
                k * u[2],
            ];

            if !in_set(scaled) {
                return false;
            }
        }
    }

    true
}

/// PROGRAM 10 (Minggu 12): Ortogonalisasi dan normalisasi Gram-Schmidt di R^3.
///
/// Kembalikan `[e1, e2, e3]` yang ortonormal dan menjangkau ruang yang sama
/// dengan vektor input, dengan `e1` sejajar `v1` dan `span(e1, e2) = span(v1, v2)`.
/// Tanda tiap vektor basis bebas.
/// Kembalikan `None` jika ada residual yang normanya <= EPS atau ada masukan
/// yang tidak berhingga.
pub fn gram_schmidt_3d(
    v1: Vec3,
    v2: Vec3,
    v3: Vec3,
) -> Option<[Vec3; 3]> {
    // Menghitung dot product dua vektor
    fn dot(a: Vec3, b: Vec3) -> f64 {
        a[0] * b[0]
            + a[1] * b[1]
            + a[2] * b[2]
    }

    // Menghitung norma dan normalisasi vektor
    fn normalize(v: Vec3) -> Option<Vec3> {
        let norm = v[0].hypot(v[1]).hypot(v[2]);

        if !norm.is_finite() || norm <= EPS {
            return None;
        }

        Some([
            v[0] / norm,
            v[1] / norm,
            v[2] / norm,
        ])
    }

    // Memeriksa validitas input
    for v in [v1, v2, v3] {
        if v.iter().any(|x| !x.is_finite()) {
            return None;
        }
    }

    // Menentukan basis ortonormal pertama
    let e1 = normalize(v1)?;

    // Mengurangi proyeksi v2 terhadap e1
    let p21 = dot(v2, e1);

    let u2 = [
        v2[0] - p21 * e1[0],
        v2[1] - p21 * e1[1],
        v2[2] - p21 * e1[2],
    ];

    // Menentukan basis ortonormal kedua
    let e2 = normalize(u2)?;

    // Mengurangi proyeksi v3 terhadap e1
    let p31 = dot(v3, e1);

    let temp = [
        v3[0] - p31 * e1[0],
        v3[1] - p31 * e1[1],
        v3[2] - p31 * e1[2],
    ];

    // Mengurangi proyeksi terhadap e2
    let p32 = dot(temp, e2);

    let u3 = [
        temp[0] - p32 * e2[0],
        temp[1] - p32 * e2[1],
        temp[2] - p32 * e2[2],
    ];

    // Menentukan basis ortonormal ketiga
    let e3 = normalize(u3)?;

    Some([e1, e2, e3])
}

/// PROGRAM 11 (Minggu 13): Transformasi linear pada vektor, T(v) = A v.
///
/// `col0` dan `col1` adalah kolom pertama dan kedua dari A.

pub fn apply_linear_transform(
    col0: [f64; 2],
    col1: [f64; 2],
    v: [f64; 2],
) -> [f64; 2] {
    [
        col0[0] * v[0] + col1[0] * v[1],
        col0[1] * v[0] + col1[1] * v[1],
    ]
}

/// Transformasi linear pada ruang matriks 2 x 2, T(M) = A M B.
///
/// `a`, `m`, `b` disimpan baris per baris: `a[0]` adalah baris pertama A.
/// Perkalian dari kiri (A) dan dari kanan (B) keduanya diterapkan.

pub fn apply_matrix_operator(a: Mat2, m: Mat2, b: Mat2) -> Mat2 {
    let mut am = [[0.0; 2]; 2];
    let mut result = [[0.0; 2]; 2];

    // Menghitung A * M
    for i in 0..2 {
        for j in 0..2 {
            for k in 0..2 {
                am[i][j] += a[i][k] * m[k][j];
            }
        }
    }

    // Menghitung (A * M) * B
    for i in 0..2 {
        for j in 0..2 {
            for k in 0..2 {
                result[i][j] += am[i][k] * b[k][j];
            }
        }
    }

    result
}

/// MINGGU 14: Nilai eigen matriks 2 x 2 dari persamaan karakteristik.
///
/// `det(A - lambda I) = lambda^2 - tr(A) lambda + det(A) = 0`.
/// Kembalikan `Some((kecil, besar))` terurut menaik. Diskriminan dalam toleransi
/// EPS dianggap nol. Kembalikan `None` jika nilai eigen kompleks atau masukan tak hingga.
pub fn eigenvalues_2x2(a: Mat2) -> Option<(f64, f64)> {
    if a.iter().flatten().any(|x| !x.is_finite()) {
        return None;
    }

    let trace = a[0][0] + a[1][1];
    let det = a[0][0] * a[1][1] - a[0][1] * a[1][0];

    let discriminant = trace * trace - 4.0 * det;

    if !discriminant.is_finite() || discriminant < -EPS {
        return None;
    }

    let sqrt_disc = if discriminant.abs() <= EPS {
        0.0
    } else {
        discriminant.sqrt()
    };

    let lambda1 = (trace - sqrt_disc) / 2.0;
    let lambda2 = (trace + sqrt_disc) / 2.0;

    Some((lambda1, lambda2))
}
/// MINGGU 14: Satu vektor basis ruang eigen untuk `lambda`, yaitu penyelesaian
/// tak nol dari `(A - lambda I) x = 0`.
///
/// Kembalikan `None` jika `lambda` bukan nilai eigen dari A.
/// Kelipatan skalar tak nol dari vektor eigen juga merupakan jawaban yang benar.

pub fn eigenspace_basis_2x2(a: Mat2, lambda: f64) -> Option<[f64; 2]> {
    if !lambda.is_finite() {
        return None;
    }

    let (l1, l2) = eigenvalues_2x2(a)?;

    if (lambda - l1).abs() > EPS
        && (lambda - l2).abs() > EPS
    {
        return None;
    }

    let b = [
        [a[0][0] - lambda, a[0][1]],
        [a[1][0], a[1][1] - lambda],
    ];

    let norm1 = b[0][0].hypot(b[0][1]);
    let norm2 = b[1][0].hypot(b[1][1]);

    let row = if norm1 >= norm2 {
        b[0]
    } else {
        b[1]
    };

    let norm = row[0].hypot(row[1]);

    if norm == 0.0 {
        return Some([1.0, 0.0]);
    }

    Some([-row[1] / norm, row[0] / norm])
}



/// MINGGU 14: Periksa apakah `v` bukan nol adalah vektor eigen untuk `lambda`.
///
/// Syaratnya `||v|| > EPS` dan `||A v - lambda v|| <= tol * ||v||`.
/// Di atas ambang norma tersebut, toleransi residu bersifat relatif terhadap
/// skala vektor. Kembalikan `false` jika ada masukan yang tidak berhingga
/// atau jika `tol < 0`.
pub fn verify_eigenvector(a: Mat2, lambda: f64, v: [f64; 2], tol: f64) -> bool {
    if a.iter().flatten().any(|x| !x.is_finite())
        || v.iter().any(|x| !x.is_finite())
        || !lambda.is_finite()
        || !tol.is_finite()
        || tol < 0.0
    {
        return false;
    }

    let scale = v[0].abs().max(v[1].abs());

    if scale == 0.0 {
        return false;
    }

    let x = v[0] / scale;
    let y = v[1] / scale;
    let norm = x.hypot(y);

    if scale <= EPS / norm {
        return false;
    }

    let av_x = a[0][0] * x + a[0][1] * y;
    let av_y = a[1][0] * x + a[1][1] * y;

    let r_x = av_x - lambda * x;
    let r_y = av_y - lambda * y;

    let residual = r_x.hypot(r_y);

    residual.is_finite() && residual <= tol * norm
}

#[cfg(test)]
mod tests;
