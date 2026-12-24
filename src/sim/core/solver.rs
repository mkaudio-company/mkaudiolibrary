/// Generic Newton-Raphson solver for nonlinear circuit equations.
///
/// Used by tubes, diodes, transistors, and other nonlinear devices.
/// Each device provides its own `f(x)` and `f'(x)` via the callback.
pub struct NewtonSolver {
    /// Maximum iterations before giving up.
    pub max_iterations: u32,
    /// Convergence tolerance, in units of the solution: iteration stops once a
    /// step is smaller than this.
    pub tolerance: f32,
    /// Voltage clamp range: [-clamp, +clamp].
    pub voltage_clamp: f32,
}

impl Default for NewtonSolver {
    fn default() -> Self {
        Self {
            max_iterations: 4,
            tolerance: 1e-4,
            voltage_clamp: 500.0,
        }
    }
}

impl NewtonSolver {
    /// Solve `F(x) = 0` starting from `x0`.
    ///
    /// `eval` takes `x` and returns `(F(x), F'(x))`.
    /// Returns the converged value of `x`.
    #[inline]
    pub fn solve<F>(&self, x: f32, eval: F) -> f32
    where
        F: Fn(f32) -> (f32, f32),
    {
        self.solve_counted(x, eval).0
    }

    /// Solve returning the iteration count (for diagnostics).
    #[inline]
    pub fn solve_counted<F>(&self, mut x: f32, eval: F) -> (f32, u32)
    where
        F: Fn(f32) -> (f32, f32),
    {
        let mut iters = 0;
        for i in 0..self.max_iterations {
            let (f_val, f_deriv) = eval(x);
            iters = i + 1;

            // Guard against zero derivative
            let deriv = if f_deriv.abs() < 1e-12 {
                if f_deriv >= 0.0 { 1e-12 } else { -1e-12 }
            } else {
                f_deriv
            };

            // Converged once the next step is negligible. The step, unlike the
            // residual, has the same unit for every equation: a residual may
            // be a current. Not taking it lets the CPU go on speculatively.
            if f_val.abs() < self.tolerance * deriv.abs() {
                break;
            }

            // Newton step, limited in size to prevent wild oscillations
            let dx = (f_val / deriv).clamp(-50.0, 50.0);
            x = (x - dx).clamp(-self.voltage_clamp, self.voltage_clamp);
        }

        (x, iters)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_solve_linear() {
        // Solve f(x) = x - 5 = 0 => x = 5
        let solver = NewtonSolver::default();
        let result = solver.solve(0.0, |x| (x - 5.0, 1.0));
        assert!((result - 5.0).abs() < 1e-4);
    }

    #[test]
    fn test_solve_quadratic() {
        // Solve f(x) = x^2 - 4 = 0 => x = 2 (starting from 1)
        let solver = NewtonSolver::default();
        let result = solver.solve(1.0, |x| (x * x - 4.0, 2.0 * x));
        assert!((result - 2.0).abs() < 1e-4);
    }

    #[test]
    fn test_voltage_clamping() {
        let solver = NewtonSolver {
            voltage_clamp: 10.0,
            ..Default::default()
        };
        // Function that would send x to infinity
        let result = solver.solve(0.0, |_x| (1.0, 1e-15));
        assert!(result.abs() <= 10.0);
    }

    #[test]
    fn small_residuals_do_not_end_the_iteration_early() {
        // 0.3 V across 1 Mohm is a current of only 0.3 uA.
        let solver = NewtonSolver::default();
        let result = solver.solve(0.0, |v| ((0.3 - v) / 1e6, -1e-6));
        assert!((result - 0.3).abs() < 1e-4, "{result}");
    }

    #[test]
    fn test_convergence_count() {
        let solver = NewtonSolver::default();
        let (result, iters) = solver.solve_counted(1.0, |x| (x * x - 4.0, 2.0 * x));
        assert!((result - 2.0).abs() < 1e-4);
        assert!(iters <= 4, "took {iters} iterations");
    }
}
