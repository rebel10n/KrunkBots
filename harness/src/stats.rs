use serde::Serialize;

pub const Z_95: f64 = 1.959_963_984_540_054;

/// 95% Wilson score interval for a binomial proportion (or score rate with draws = 0.5).
#[derive(Debug, Clone, Serialize)]
pub struct WilsonInterval {
    pub successes: f64,
    pub n: usize,
    pub rate: f64,
    pub ci95_low: f64,
    pub ci95_high: f64,
}

impl WilsonInterval {
    pub fn compute(successes: f64, n: usize) -> Self {
        if n == 0 {
            return Self {
                successes: 0.0,
                n: 0,
                rate: 0.0,
                ci95_low: 0.0,
                ci95_high: 0.0,
            };
        }
        let nf = n as f64;
        let p = (successes / nf).clamp(0.0, 1.0);
        let z2 = Z_95 * Z_95;
        let denom = 1.0 + z2 / nf;
        let center = (p + z2 / (2.0 * nf)) / denom;
        let half = (Z_95 / denom) * ((p * (1.0 - p) / nf) + (z2 / (4.0 * nf * nf))).max(0.0).sqrt();
        let lo = if successes <= 0.0 {
            0.0
        } else {
            (center - half).clamp(0.0, 1.0)
        };
        let hi = if successes >= nf {
            1.0
        } else {
            (center + half).clamp(0.0, 1.0)
        };
        Self {
            successes,
            n,
            rate: p,
            ci95_low: lo,
            ci95_high: hi,
        }
    }
}

/// Mean with 95% Student-t / normal confidence interval across episodes.
#[derive(Debug, Clone, Serialize)]
pub struct MeanInterval {
    pub n: usize,
    pub mean: f64,
    pub sd: f64,
    pub ci95_low: f64,
    pub ci95_high: f64,
}

impl MeanInterval {
    pub fn compute(samples: &[f64]) -> Self {
        let valid: Vec<f64> = samples.iter().copied().filter(|v| v.is_finite()).collect();
        let n = valid.len();
        if n == 0 {
            return Self {
                n: 0,
                mean: 0.0,
                sd: 0.0,
                ci95_low: 0.0,
                ci95_high: 0.0,
            };
        }
        let nf = n as f64;
        let mean = valid.iter().sum::<f64>() / nf;
        if n == 1 {
            return Self {
                n: 1,
                mean,
                sd: 0.0,
                ci95_low: mean,
                ci95_high: mean,
            };
        }
        let var = valid.iter().map(|v| (v - mean) * (v - mean)).sum::<f64>() / (nf - 1.0);
        let sd = var.max(0.0).sqrt();
        let t_crit = t_crit_95(n - 1);
        let half = t_crit * sd / nf.sqrt();
        Self {
            n,
            mean,
            sd,
            ci95_low: mean - half,
            ci95_high: mean + half,
        }
    }
}

/// Paired episode difference summary with paired t-test, Cohen's d_z, and exact sign test.
#[derive(Debug, Clone, Serialize)]
pub struct PairedTest {
    pub n_pairs: usize,
    pub mean_diff: f64,
    pub sd_diff: f64,
    pub ci95_low: f64,
    pub ci95_high: f64,
    pub t_stat: f64,
    pub t_p_two_sided: f64,
    pub cohens_dz: f64,
    pub sign_wins_a: usize,
    pub sign_wins_b: usize,
    pub sign_ties: usize,
    pub sign_p_two_sided: f64,
}

impl PairedTest {
    pub fn compute(diffs: &[f64]) -> Self {
        let valid: Vec<f64> = diffs.iter().copied().filter(|v| v.is_finite()).collect();
        let n = valid.len();
        if n == 0 {
            return Self {
                n_pairs: 0,
                mean_diff: 0.0,
                sd_diff: 0.0,
                ci95_low: 0.0,
                ci95_high: 0.0,
                t_stat: 0.0,
                t_p_two_sided: 1.0,
                cohens_dz: 0.0,
                sign_wins_a: 0,
                sign_wins_b: 0,
                sign_ties: 0,
                sign_p_two_sided: 1.0,
            };
        }
        let mut wins_a = 0usize;
        let mut wins_b = 0usize;
        let mut ties = 0usize;
        for &d in &valid {
            if d > 1e-12 {
                wins_a += 1;
            } else if d < -1e-12 {
                wins_b += 1;
            } else {
                ties += 1;
            }
        }
        let sign_p = exact_sign_test_two_sided(wins_a, wins_b);

        let nf = n as f64;
        let mean_diff = valid.iter().sum::<f64>() / nf;
        if n == 1 {
            return Self {
                n_pairs: 1,
                mean_diff,
                sd_diff: 0.0,
                ci95_low: mean_diff,
                ci95_high: mean_diff,
                t_stat: 0.0,
                t_p_two_sided: 1.0,
                cohens_dz: 0.0,
                sign_wins_a: wins_a,
                sign_wins_b: wins_b,
                sign_ties: ties,
                sign_p_two_sided: sign_p,
            };
        }
        let var = valid
            .iter()
            .map(|d| (d - mean_diff) * (d - mean_diff))
            .sum::<f64>()
            / (nf - 1.0);
        let sd_diff = var.max(0.0).sqrt();
        let se = sd_diff / nf.sqrt();
        let t_crit = t_crit_95(n - 1);
        let half = t_crit * se;
        let (t_stat, t_p) = if se <= 1e-15 {
            if mean_diff.abs() <= 1e-15 {
                (0.0, 1.0)
            } else {
                (if mean_diff > 0.0 { f64::INFINITY } else { f64::NEG_INFINITY }, 0.0)
            }
        } else {
            let t = mean_diff / se;
            let p = student_t_two_sided_p(t.abs(), (n - 1) as f64);
            (t, p)
        };
        let cohens_dz = if sd_diff <= 1e-15 {
            0.0
        } else {
            mean_diff / sd_diff
        };

        Self {
            n_pairs: n,
            mean_diff,
            sd_diff,
            ci95_low: mean_diff - half,
            ci95_high: mean_diff + half,
            t_stat,
            t_p_two_sided: t_p,
            cohens_dz,
            sign_wins_a: wins_a,
            sign_wins_b: wins_b,
            sign_ties: ties,
            sign_p_two_sided: sign_p,
        }
    }
}

/// Exact two-sided binomial sign test p-value for H0: p = 0.5.
pub fn exact_sign_test_two_sided(k_pos: usize, k_neg: usize) -> f64 {
    let n = k_pos + k_neg;
    if n == 0 {
        return 1.0;
    }
    let k = k_pos.min(k_neg);
    let log_half_n = -(n as f64) * std::f64::consts::LN_2;
    let mut sum = 0.0;
    for i in 0..=k {
        let log_c = ln_gamma((n + 1) as f64) - ln_gamma((i + 1) as f64) - ln_gamma((n - i + 1) as f64);
        sum += (log_c + log_half_n).exp();
    }
    (2.0 * sum).min(1.0)
}

/// Two-sided critical value t_{0.975, df} using a small lookup + Cornish-Fisher expansion.
pub fn t_crit_95(df: usize) -> f64 {
    match df {
        0 => Z_95,
        1 => 12.706_204_736_432,
        2 => 4.302_652_729_696,
        3 => 3.182_446_305_284,
        4 => 2.776_445_105_198,
        5 => 2.570_581_835_636,
        6 => 2.446_911_851_145,
        7 => 2.364_624_251_593,
        8 => 2.306_004_135_204,
        9 => 2.262_157_162_854,
        10 => 2.228_138_851_986,
        11 => 2.200_985_160_092,
        12 => 2.178_812_829_667,
        15 => 2.131_449_545_560,
        20 => 2.085_963_447_266,
        24 => 2.063_898_561_628,
        30 => 2.042_272_456_301,
        _ => {
            let d = df as f64;
            let z = Z_95;
            let z3 = z * z * z;
            let z5 = z3 * z * z;
            let z7 = z5 * z * z;
            z + (z3 + z) / (4.0 * d)
                + (5.0 * z5 + 16.0 * z3 + 3.0 * z) / (96.0 * d * d)
                + (3.0 * z7 + 19.0 * z5 + 17.0 * z3 - 15.0 * z) / (384.0 * d * d * d)
        }
    }
}

/// Two-sided p-value for Student's t distribution via regularized incomplete beta.
pub fn student_t_two_sided_p(abs_t: f64, df: f64) -> f64 {
    if !abs_t.is_finite() {
        return 0.0;
    }
    if abs_t == 0.0 || df <= 0.0 {
        return 1.0;
    }
    let x = df / (df + abs_t * abs_t);
    betai(0.5 * df, 0.5, x).clamp(0.0, 1.0)
}

/// Lanczos approximation for ln(Gamma(x)), x > 0.
fn ln_gamma(x: f64) -> f64 {
    const COEF: [f64; 6] = [
        76.180_091_729_471_46,
        -86.505_320_329_416_77,
        24.014_098_240_830_91,
        -1.231_739_572_450_155,
        0.001_208_650_973_866_179,
        -0.000_005_395_239_384_953,
    ];
    let mut y = x;
    let mut tmp = x + 5.5;
    tmp -= (x + 0.5) * tmp.ln();
    let mut ser = 1.000_000_000_190_015;
    for &c in &COEF {
        y += 1.0;
        ser += c / y;
    }
    -tmp + (2.506_628_274_631_000_5 * ser / x).ln()
}

/// Regularized incomplete beta I_x(a, b) using Lentz continued fraction.
fn betai(a: f64, b: f64, x: f64) -> f64 {
    if x <= 0.0 {
        return 0.0;
    }
    if x >= 1.0 {
        return 1.0;
    }
    let bt = (ln_gamma(a + b) - ln_gamma(a) - ln_gamma(b) + a * x.ln() + b * (1.0 - x).ln()).exp();
    if x < (a + 1.0) / (a + b + 2.0) {
        bt * betacf(a, b, x) / a
    } else {
        1.0 - bt * betacf(b, a, 1.0 - x) / b
    }
}

fn betacf(a: f64, b: f64, x: f64) -> f64 {
    const MAX_IT: usize = 200;
    const EPS: f64 = 3.0e-12;
    const FPMIN: f64 = 1.0e-30;

    let qab = a + b;
    let qap = a + 1.0;
    let qam = a - 1.0;
    let mut c = 1.0;
    let mut d = 1.0 - qab * x / qap;
    if d.abs() < FPMIN {
        d = FPMIN;
    }
    d = 1.0 / d;
    let mut h = d;
    for m in 1..=MAX_IT {
        let mf = m as f64;
        let m2 = 2.0 * mf;
        let aa = mf * (b - mf) * x / ((qam + m2) * (a + m2));
        d = 1.0 + aa * d;
        if d.abs() < FPMIN {
            d = FPMIN;
        }
        c = 1.0 + aa / c;
        if c.abs() < FPMIN {
            c = FPMIN;
        }
        d = 1.0 / d;
        h *= d * c;

        let aa2 = -(a + mf) * (qab + mf) * x / ((a + m2) * (qap + m2));
        d = 1.0 + aa2 * d;
        if d.abs() < FPMIN {
            d = FPMIN;
        }
        c = 1.0 + aa2 / c;
        if c.abs() < FPMIN {
            c = FPMIN;
        }
        d = 1.0 / d;
        let del = d * c;
        h *= del;
        if (del - 1.0).abs() < EPS {
            break;
        }
    }
    h
}

/// Holm-Bonferroni step-down adjusted p-values for multiple comparisons.
/// Preserves the input ordering; each adjusted p-value is clamped to [0.0, 1.0].
pub fn holm_bonferroni(p_values: &[f64]) -> Vec<f64> {
    let m = p_values.len();
    if m == 0 {
        return Vec::new();
    }
    let mut order: Vec<usize> = (0..m).collect();
    order.sort_by(|&a, &b| {
        let pa = if p_values[a].is_finite() { p_values[a].clamp(0.0, 1.0) } else { 1.0 };
        let pb = if p_values[b].is_finite() { p_values[b].clamp(0.0, 1.0) } else { 1.0 };
        pa.total_cmp(&pb)
    });
    let mut adjusted = vec![1.0; m];
    let mut running_max = 0.0f64;
    for (rank, &idx) in order.iter().enumerate() {
        let p = if p_values[idx].is_finite() { p_values[idx].clamp(0.0, 1.0) } else { 1.0 };
        let mult = (m - rank) as f64;
        let adj = (p * mult).min(1.0);
        running_max = running_max.max(adj);
        adjusted[idx] = running_max;
    }
    adjusted
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wilson_bounds_and_symmetry() {
        let w = WilsonInterval::compute(50.0, 100);
        assert!((w.rate - 0.5).abs() < 1e-12);
        assert!((w.ci95_low - (1.0 - w.ci95_high)).abs() < 1e-9);
        assert!(w.ci95_low > 0.39 && w.ci95_low < 0.41);
        assert!(w.ci95_high > 0.59 && w.ci95_high < 0.61);

        let w0 = WilsonInterval::compute(0.0, 48);
        assert_eq!(w0.ci95_low, 0.0);
        assert!(w0.ci95_high > 0.05 && w0.ci95_high < 0.10);
    }

    #[test]
    fn paired_t_and_sign_test_known_case() {
        // 8 positive differences with small variance -> strongly significant.
        let diffs = vec![2.0, 2.1, 1.9, 2.2, 1.8, 2.0, 2.3, 1.7];
        let pt = PairedTest::compute(&diffs);
        assert_eq!(pt.n_pairs, 8);
        assert_eq!(pt.sign_wins_a, 8);
        assert_eq!(pt.sign_wins_b, 0);
        assert!((pt.sign_p_two_sided - (2.0 / 256.0)).abs() < 1e-12);
        assert!(pt.t_p_two_sided < 1e-6);
        assert!(pt.cohens_dz > 5.0);
    }

    #[test]
    fn student_t_p_reference_value() {
        // t = 2.2281, df = 10 -> two-sided p ~= 0.05
        let p = student_t_two_sided_p(2.228_138_851_986, 10.0);
        assert!((p - 0.05).abs() < 1e-4, "got p={p}");
    }

    #[test]
    fn holm_bonferroni_monotonic_adjustment() {
        let raw = vec![0.01, 0.04, 0.02, 0.005];
        let adj = holm_bonferroni(&raw);
        // Sorted: 0.005*4=0.02, 0.01*3=0.03, 0.02*2=0.04, 0.04*1=0.04
        assert!((adj[3] - 0.02).abs() < 1e-12);
        assert!((adj[0] - 0.03).abs() < 1e-12);
        assert!((adj[2] - 0.04).abs() < 1e-12);
        assert!((adj[1] - 0.04).abs() < 1e-12);
    }
}
