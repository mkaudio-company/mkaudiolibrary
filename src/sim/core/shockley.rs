//! Diodes behind a resistor: the one equation shared by the diode clippers and
//! the WDF diode ports.

/// More than Newton's method ever needs here, see [`newton`].
const MAX_ITERATIONS: usize = 16;

/// Voltage across a diode fed by a `source` voltage through a `resistance`.
///
/// Solves `(source - v) / resistance = is * (exp(v / n_vt) - 1)`.
///
/// # Arguments
/// * `source` - Source voltage
/// * `resistance` - Series resistance in ohms
/// * `is` - Saturation current of the diode in amps
/// * `n_vt` - Emission coefficient times thermal voltage
#[inline]
pub(crate) fn diode_voltage(source: f32, resistance: f32, is: f32, n_vt: f32) -> f32 {
    // In units of `n_vt`: x + k * (exp(x) - 1) = s
    let k = resistance * is / n_vt;
    let s = source / n_vt;
    let start = if s > 0.0 { upper_bound(s, k) } else { 0.0 };
    n_vt * newton(start, |x| {
        let exp = x.exp();
        (x + k * (exp - 1.0) - s, 1.0 + k * exp)
    })
}

/// Voltage across two anti-parallel diodes fed by a `source` voltage through a
/// `resistance`.
///
/// Solves `(source - v) / resistance = 2 * is * sinh(v / n_vt)`; the arguments
/// are those of [`diode_voltage`].
#[inline]
pub(crate) fn diode_pair_voltage(source: f32, resistance: f32, is: f32, n_vt: f32) -> f32 {
    // In units of `n_vt`, and for the positive half of an odd function:
    // x + k * (exp(x) - exp(-x)) = s
    let k = resistance * is / n_vt;
    let s = source.abs() / n_vt;
    let x = newton(upper_bound(s, k), |x| {
        let exp = x.exp();
        let inverse = 1.0 / exp;
        (x + k * (exp - inverse) - s, 1.0 + k * (exp + inverse))
    });
    (n_vt * x).copysign(source)
}

/// The least of two upper bounds for a solution: neither the resistor nor the
/// diode voltage can be negative while the source is positive.
#[inline]
fn upper_bound(s: f32, k: f32) -> f32 {
    s.min((s / k).ln_1p())
}

/// Newton's method on a function that is increasing and convex, starting at or
/// above its root. It therefore approaches the root from above without
/// overshooting, and needs no guess from the previous sample.
#[inline]
fn newton(mut x: f32, eval: impl Fn(f32) -> (f32, f32)) -> f32 {
    for _ in 0..MAX_ITERATIONS {
        let (value, slope) = eval(x);
        // Converged once the next step is negligible, see also `NewtonSolver`.
        if value.abs() <= 1e-5 * (1.0 + x.abs()) * slope {
            break;
        }
        x -= value / slope;
    }
    x
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Bisection in f64.
    fn reference(source: f64, r: f64, current: impl Fn(f64) -> f64) -> f32 {
        let (mut low, mut high) = (-source.abs(), source.abs());
        for _ in 0..200 {
            let mid = 0.5 * (low + high);
            if (source - mid) / r > current(mid) {
                low = mid;
            } else {
                high = mid;
            }
        }
        low as f32
    }

    #[test]
    fn solves_the_equation_for_any_level_and_diode() {
        for (is, n_vt) in [(1e-12, 0.049), (1e-6, 0.031), (1e-20, 0.0516)] {
            for r in [1.0, 4_700.0, 1e6] {
                for source in [1e-6, 1e-3, 0.1, 0.4, 1.0, 5.0, 100.0] {
                    for source in [source, -source] as [f64; 2] {
                        let args = (source as f32, r as f32, is as f32, n_vt as f32);
                        let tolerance = 1e-5 * (1.0 + source.abs() as f32);

                        let v = diode_voltage(args.0, args.1, args.2, args.3);
                        let expected = reference(source, r, |v| is * (v / n_vt).exp_m1());
                        assert!((v - expected).abs() < tolerance, "{args:?}: {v} {expected}");

                        let v = diode_pair_voltage(args.0, args.1, args.2, args.3);
                        let expected = reference(source, r, |v| 2.0 * is * (v / n_vt).sinh());
                        assert!((v - expected).abs() < tolerance, "{args:?}: {v} {expected}");
                    }
                }
            }
        }
    }
}
