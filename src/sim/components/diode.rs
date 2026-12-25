//! Diode clipper stages (single and anti-parallel pairs) via the Shockley
//! diode equation solved with Newton-Raphson.

use crate::dsp::parameter::Parameter;
use crate::sim::components::CircuitComponent;
use crate::sim::core::shockley::{diode_pair_voltage, diode_voltage};

/// Diode parameters for the Shockley equation: I = Is * (exp(V/(n*Vt)) - 1).
#[derive(Clone, Debug)]
pub struct DiodeParams {
    /// Saturation current (amps).
    pub is: f32,
    /// Emission coefficient.
    pub n: f32,
    /// Thermal voltage (~0.0258V at room temperature).
    pub vt: f32,
}

/// Standard silicon diode (1N4148-like).
pub const DIODE_SILICON: DiodeParams = DiodeParams {
    is: 1e-12,
    n: 1.9,
    vt: 0.0258,
};

/// Germanium diode (lower forward voltage).
pub const DIODE_GERMANIUM: DiodeParams = DiodeParams {
    is: 1e-6,
    n: 1.2,
    vt: 0.0258,
};

/// LED (higher forward voltage, very low saturation current).
pub const DIODE_LED: DiodeParams = DiodeParams {
    is: 1e-20,
    n: 2.0,
    vt: 0.0258,
};

/// Everything the two clippers have in common; they differ in how they turn a
/// source voltage into a diode voltage.
struct ClipperStage {
    params: DiodeParams,
    /// Load resistance (ohms).
    resistance: f32,
    /// Smoothed threshold parameter (voltage scale).
    threshold: Parameter,
}

impl ClipperStage {
    fn new(params: DiodeParams, resistance: f32) -> Self {
        Self {
            params,
            resistance,
            threshold: Parameter::new(1.0),
        }
    }

    fn prepare(&mut self) {
        self.threshold.reset(self.threshold.target);
    }

    /// Clip a block with `solve(source, resistance, is, n * vt)`.
    #[inline]
    fn process_block(
        &mut self,
        input: &[f32],
        output: &mut [f32],
        solve: impl Fn(f32, f32, f32, f32) -> f32,
    ) {
        let is = self.params.is;
        let n_vt = self.params.n * self.params.vt;

        for (sample_in, sample_out) in input.iter().zip(output) {
            self.threshold.step();

            // Scale input to voltage range (threshold controls the voltage swing)
            let scale = self.threshold.value;
            let vd = solve(sample_in * scale, self.resistance, is, n_vt);

            // Normalize output back to audio range
            let out = if scale.abs() > 1e-12 { vd / scale } else { 0.0 };
            *sample_out = out.clamp(-1.0, 1.0);
        }
    }
}

/// Single diode clipper circuit.
///
/// Circuit topology: input voltage source → resistor R → diode to ground.
///
/// Solves `F(Vd) = (Vin - Vd)/R - Is*(exp(Vd/(n*Vt)) - 1) = 0` per sample
/// using Newton-Raphson.
pub struct DiodeClipper {
    stage: ClipperStage,
}

impl DiodeClipper {
    /// Create a new diode clipper with the given diode model and load resistance.
    pub fn new(params: DiodeParams, resistance: f32) -> Self {
        Self {
            stage: ClipperStage::new(params, resistance),
        }
    }

    /// Set the threshold parameter (scales the input voltage range).
    pub fn set_threshold(&mut self, value: f32) {
        self.stage.threshold.set(value);
    }

    /// Evaluate the Shockley diode current: I = Is * (exp(V/(n*Vt)) - 1).
    #[cfg(test)]
    fn diode_current(&self, vd: f32) -> f32 {
        let params = &self.stage.params;
        params.is * ((vd / (params.n * params.vt)).exp() - 1.0)
    }
}

impl CircuitComponent for DiodeClipper {
    fn prepare(&mut self, _sample_rate: f32) {
        self.stage.prepare();
    }

    fn process_block(&mut self, input: &[f32], output: &mut [f32]) {
        self.stage.process_block(input, output, diode_voltage);
    }

    fn update_parameters(&mut self) {
        // Parameters are smoothed per-sample in process_block
    }
}

/// Anti-parallel diode clipper (two diodes in opposite directions).
///
/// Produces symmetric clipping. The total diode current is:
/// `I_total = 2*Is*sinh(Vd/(n*Vt))`
///
/// Solves `F(Vd) = (Vin - Vd)/R - 2*Is*sinh(Vd/(n*Vt)) = 0`.
pub struct AntiParallelDiodeClipper {
    stage: ClipperStage,
}

impl AntiParallelDiodeClipper {
    /// Create a new anti-parallel diode clipper.
    pub fn new(params: DiodeParams, resistance: f32) -> Self {
        Self {
            stage: ClipperStage::new(params, resistance),
        }
    }

    /// Set the threshold parameter (scales the input voltage range).
    pub fn set_threshold(&mut self, value: f32) {
        self.stage.threshold.set(value);
    }
}

impl CircuitComponent for AntiParallelDiodeClipper {
    fn prepare(&mut self, _sample_rate: f32) {
        self.stage.prepare();
    }

    fn process_block(&mut self, input: &[f32], output: &mut [f32]) {
        self.stage.process_block(input, output, diode_pair_voltage);
    }

    fn update_parameters(&mut self) {
        // Parameters are smoothed per-sample in process_block
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::needless_range_loop)]
    use super::*;

    #[test]
    fn test_silicon_diode_iv_curve() {
        // Verify Shockley equation for a silicon diode.
        let clipper = DiodeClipper::new(DIODE_SILICON.clone(), 4700.0);

        for i in 0..100 {
            let vd = -0.5 + 1.5 * (i as f32) / 100.0;
            let current = clipper.diode_current(vd);

            // Current should be non-NaN and non-Inf
            assert!(!current.is_nan(), "I(Vd={vd}) is NaN");
            assert!(!current.is_infinite(), "I(Vd={vd}) is Inf");

            // For reverse bias (vd < 0), current should be very small
            if vd < -0.1 {
                assert!(
                    current.abs() < 1e-10,
                    "Reverse current at Vd={vd} is {current}, expected ~0"
                );
            }

            // For strong forward bias (vd > 0.8), current should be positive and growing
            if vd > 0.8 {
                assert!(
                    current > 1e-6,
                    "Forward current at Vd={vd} is {current}, expected significant"
                );
            }
        }
    }

    #[test]
    fn test_germanium_diode_iv_curve() {
        // Germanium has higher Is, so it turns on at lower voltages.
        let clipper = DiodeClipper::new(DIODE_GERMANIUM.clone(), 4700.0);

        // Germanium should conduct more at 0.3V than silicon does
        let current_ge = clipper.diode_current(0.3);
        let clipper_si = DiodeClipper::new(DIODE_SILICON.clone(), 4700.0);
        let current_si = clipper_si.diode_current(0.3);

        assert!(
            current_ge > current_si,
            "Germanium current ({current_ge}) should exceed silicon ({current_si}) at 0.3V"
        );
    }

    #[test]
    fn test_shockley_equation_matches() {
        // Directly verify Shockley equation: I = Is * (exp(V/(n*Vt)) - 1)
        let params = DIODE_SILICON.clone();
        let clipper = DiodeClipper::new(params.clone(), 4700.0);

        let vd = 0.5;
        let expected = params.is * ((vd / (params.n * params.vt)).exp() - 1.0);
        let actual = clipper.diode_current(vd);

        let rel_err = if expected.abs() > 1e-20 {
            (actual - expected).abs() / expected.abs()
        } else {
            (actual - expected).abs()
        };
        assert!(
            rel_err < 1e-4,
            "Shockley mismatch at {vd}V: expected={expected}, actual={actual}, rel_err={rel_err}"
        );
    }

    #[test]
    fn test_diode_clipper_sine() {
        let mut clipper = DiodeClipper::new(DIODE_SILICON.clone(), 4700.0);
        clipper.set_threshold(5.0); // 5V peak-to-peak input range
        clipper.prepare(44100.0);

        let block_size = 256;
        let mut input = vec![0.0f32; block_size];
        let mut output = vec![0.0f32; block_size];

        // Generate a 1kHz sine wave at full scale
        for i in 0..block_size {
            input[i] = (2.0 * std::f32::consts::PI * 1000.0 * i as f32 / 44100.0).sin();
        }

        clipper.process_block(&input, &mut output);

        // Verify: bounded, no NaN, non-silent
        let mut has_nonzero = false;
        for &s in &output {
            assert!(!s.is_nan(), "output contains NaN");
            assert!(!s.is_infinite(), "output contains Inf");
            assert!(s.abs() <= 1.0, "output {s} exceeds [-1, 1]");
            if s.abs() > 0.001 {
                has_nonzero = true;
            }
        }
        assert!(has_nonzero, "output is all zeros");

        // The diode should clip the positive half more than the negative half
        let max_pos = output.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
        let max_neg = output.iter().cloned().fold(f32::INFINITY, f32::min);
        assert!(
            max_pos < 1.0 || max_neg.abs() < 1.0,
            "expected clipping to reduce amplitude"
        );
    }

    #[test]
    fn test_anti_parallel_clipper_sine() {
        let mut clipper = AntiParallelDiodeClipper::new(DIODE_SILICON.clone(), 4700.0);
        clipper.set_threshold(5.0);
        clipper.prepare(44100.0);

        let block_size = 256;
        let mut input = vec![0.0f32; block_size];
        let mut output = vec![0.0f32; block_size];

        for i in 0..block_size {
            input[i] = (2.0 * std::f32::consts::PI * 1000.0 * i as f32 / 44100.0).sin();
        }

        clipper.process_block(&input, &mut output);

        // Verify: bounded, no NaN, non-silent
        let mut has_nonzero = false;
        for &s in &output {
            assert!(!s.is_nan(), "output contains NaN");
            assert!(!s.is_infinite(), "output contains Inf");
            assert!(s.abs() <= 1.0, "output {s} exceeds [-1, 1]");
            if s.abs() > 0.001 {
                has_nonzero = true;
            }
        }
        assert!(has_nonzero, "output is all zeros");
    }

    #[test]
    fn test_anti_parallel_clipper_symmetric() {
        // Anti-parallel diodes should produce symmetric clipping.
        let mut clipper = AntiParallelDiodeClipper::new(DIODE_SILICON.clone(), 4700.0);
        clipper.set_threshold(5.0);
        clipper.prepare(44100.0); // applies the threshold at once

        // Process several cycles so the solver reaches steady state
        let block_size = 2048;
        let mut input = vec![0.0f32; block_size];
        let mut output = vec![0.0f32; block_size];

        let freq = 440.0;
        for i in 0..block_size {
            input[i] = (2.0 * std::f32::consts::PI * freq * i as f32 / 44100.0).sin();
        }

        clipper.process_block(&input, &mut output);

        // Measure peaks from the second half (after settling)
        let half = block_size / 2;
        let max_pos = output[half..]
            .iter()
            .cloned()
            .fold(f32::NEG_INFINITY, f32::max);
        let max_neg = output[half..].iter().cloned().fold(f32::INFINITY, f32::min);

        // Symmetric: |max_pos| ≈ |max_neg|
        let asymmetry = (max_pos.abs() - max_neg.abs()).abs();
        assert!(
            asymmetry < 0.1,
            "anti-parallel clipping is asymmetric: pos={max_pos}, neg={max_neg}, asymmetry={asymmetry}"
        );
    }

    #[test]
    fn quiet_signals_pass_unclipped() {
        let input = [0.0, 0.1, 0.2, 0.3, 0.2, 0.1, -0.1, -0.3];
        let mut single = DiodeClipper::new(DIODE_SILICON.clone(), 4700.0);
        let mut pair = AntiParallelDiodeClipper::new(DIODE_SILICON.clone(), 4700.0);
        let clippers: [&mut dyn CircuitComponent; 2] = [&mut single, &mut pair];
        for clipper in clippers {
            let mut output = [0.0; 8];
            clipper.prepare(44100.0);
            clipper.process_block(&input, &mut output);
            for (x, y) in input.iter().zip(&output) {
                assert!((x - y).abs() < 1e-3, "{x} became {y}");
            }
        }
    }
}
