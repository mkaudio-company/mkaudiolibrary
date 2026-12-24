use no_denormals::*;

/// Trait for circuit components used in MNA simulation.
///
/// Components connect two nodes and contribute to the circuit's
/// admittance matrix (Y) and current source vector (J).
///
/// # Node Indexing
/// - Node 0 is ground (reference)
/// - Nodes 1+ are circuit nodes (1-indexed in the circuit, 0-indexed in arrays)
pub trait Component {
    /// Get the node indices this component connects (node_a, node_b).
    /// Node 0 represents ground.
    fn nodes(&self) -> (i32, i32);

    /// Return the equivalent conductance for the static Y matrix.
    /// Called once during preprocessing.
    fn get_conductance(&self, dt: f32) -> f32;

    /// Return the equivalent current source for the dynamic J vector,
    /// positive when it flows into node_a (and out of node_b).
    /// Called every sample for reactive components.
    fn get_current_source(&self, dt: f32) -> f32;

    /// Update internal state after solving node voltages.
    /// Called every sample for reactive components to store history.
    fn update_state(&mut self, v_a: f32, v_b: f32, dt: f32);

    /// Forget any stored history. Called by [`Circuit::reset`].
    ///
    /// Does nothing by default, which suits memoryless components.
    fn reset(&mut self) {}
}

/// Resistor component (memoryless).
///
/// A linear resistor with constant conductance G = 1/R.
/// Contributes only to the static Y matrix.
pub struct Resistor {
    node_a: i32,
    node_b: i32,
    conductance: f32,
}
impl Resistor {
    /// Create a new resistor between two nodes.
    ///
    /// # Arguments
    /// * `n1`, `n2` - Node indices (0 = ground)
    /// * `resistance` - Resistance in Ohms
    pub fn new(n1: i32, n2: i32, resistance: f32) -> Self {
        Self {
            node_a: n1,
            node_b: n2,
            conductance: 1.0 / resistance,
        }
    }
}
impl Component for Resistor {
    fn nodes(&self) -> (i32, i32) {
        (self.node_a, self.node_b)
    }
    fn get_conductance(&self, _dt: f32) -> f32 {
        self.conductance
    }
    fn get_current_source(&self, _dt: f32) -> f32 {
        0.0
    }
    fn update_state(&mut self, _v_a: f32, _v_b: f32, _dt: f32) {}
}

/// Capacitor component with voltage memory.
///
/// Uses backward Euler companion model:
/// - Equivalent conductance: G = C / dt
/// - Equivalent current source: J = G * V_previous
pub struct Capacitor {
    node_a: i32,
    node_b: i32,
    capacitance: f32,
    prev_voltage: f32,
}
impl Capacitor {
    /// Create a new capacitor between two nodes.
    ///
    /// # Arguments
    /// * `n1`, `n2` - Node indices (0 = ground)
    /// * `capacitance` - Capacitance in Farads
    pub fn new(n1: i32, n2: i32, capacitance: f32) -> Self {
        Self {
            node_a: n1,
            node_b: n2,
            capacitance,
            prev_voltage: 0.0,
        }
    }
}
impl Component for Capacitor {
    fn nodes(&self) -> (i32, i32) {
        (self.node_a, self.node_b)
    }
    fn get_conductance(&self, dt: f32) -> f32 {
        self.capacitance / dt
    }
    fn get_current_source(&self, dt: f32) -> f32 {
        (self.capacitance / dt) * self.prev_voltage
    }
    fn update_state(&mut self, v_a: f32, v_b: f32, _dt: f32) {
        self.prev_voltage = v_a - v_b;
    }
    fn reset(&mut self) {
        self.prev_voltage = 0.0;
    }
}

/// Inductor component with current memory.
///
/// Uses backward Euler companion model:
/// - Equivalent conductance: G = dt / L
/// - Equivalent current source: J = -I_previous
pub struct Inductor {
    node_a: i32,
    node_b: i32,
    inductance: f32,
    prev_current: f32,
}
impl Inductor {
    /// Create a new inductor between two nodes.
    ///
    /// # Arguments
    /// * `n1`, `n2` - Node indices (0 = ground)
    /// * `inductance` - Inductance in Henrys
    pub fn new(n1: i32, n2: i32, inductance: f32) -> Self {
        Self {
            node_a: n1,
            node_b: n2,
            inductance,
            prev_current: 0.0,
        }
    }
}
impl Component for Inductor {
    fn nodes(&self) -> (i32, i32) {
        (self.node_a, self.node_b)
    }
    fn get_conductance(&self, dt: f32) -> f32 {
        dt / self.inductance
    }
    fn get_current_source(&self, _dt: f32) -> f32 {
        -self.prev_current
    }

    fn update_state(&mut self, v_a: f32, v_b: f32, dt: f32) {
        let voltage = v_a - v_b;
        self.prev_current += (voltage * dt) / self.inductance;
    }
    fn reset(&mut self) {
        self.prev_current = 0.0;
    }
}

/// Real-time circuit simulation engine using Modified Nodal Analysis (MNA).
///
/// Solves linear circuits sample-by-sample using companion models for
/// reactive components (capacitors, inductors). The algorithm:
///
/// 1. **Preprocess** (once): Build static admittance matrix Y from components
///    and factor it
/// 2. **Per-sample**: Update current vector J, solve Y*V=J, update component states
///
/// # Node Convention
/// - Node 0 is ground (implicit, not stored in arrays)
/// - Node 1 is the input node (voltage source injection point)
/// - Other nodes are numbered 2, 3, etc.
///
/// # Solver
/// Uses LU decomposition with partial pivoting for numerical stability. Y does
/// not change between samples, so the `O(n^3)` factorization happens once in
/// [`preprocess`](Self::preprocess) and each sample only needs an `O(n^2)`
/// substitution. The matrix is `f64`, because the conductances of a typical
/// circuit span more orders of magnitude than `f32` has digits.
pub struct Circuit {
    components: Vec<Box<dyn Component + Send + Sync>>,
    num_nodes: usize,
    // L (below the diagonal, unit diagonal implied) and U of the row-permuted Y.
    lu: Box<[f64]>,
    // Reciprocal pivots; 0 for nodes that nothing determines the voltage of.
    inverse_pivots: Box<[f64]>,
    // Row of Y that ended up in each row of `lu`.
    permutation: Box<[usize]>,
    source_conductance: f64,
    j: Box<[f64]>,
    nodes: Box<[f64]>,
    dt: f32,
}

/// Array index of a node, or `None` for ground.
#[inline]
fn node_index(node: i32) -> Option<usize> {
    (node > 0).then(|| node as usize - 1)
}

impl Circuit {
    /// Create a new circuit with the given sample rate and number of nodes.
    pub fn new(sample_rate: f32, num_nodes: usize) -> Self {
        let matrix_size = num_nodes * num_nodes;
        Self {
            components: Vec::new(),
            num_nodes,
            lu: vec![0.0; matrix_size].into_boxed_slice(),
            inverse_pivots: vec![0.0; num_nodes].into_boxed_slice(),
            permutation: (0..num_nodes).collect(),
            source_conductance: 0.0,
            j: vec![0.0; num_nodes].into_boxed_slice(),
            nodes: vec![0.0; num_nodes].into_boxed_slice(),
            dt: 1.0 / sample_rate,
        }
    }

    /// Get the number of nodes in the circuit.
    pub fn get_nodes(&self) -> usize {
        self.num_nodes
    }

    /// Get the number of devices (components) in the circuit.
    pub fn get_devices(&self) -> usize {
        self.components.len()
    }

    /// Add a component to the circuit.
    ///
    /// Takes effect with the next call to [`preprocess`](Self::preprocess).
    ///
    /// # Panics
    /// Panics if the component connects to a node the circuit doesn't have.
    pub fn add_component(&mut self, component: Box<dyn Component + Send + Sync>) {
        let (n1, n2) = component.nodes();
        assert!(
            n1.max(n2) <= self.num_nodes as i32,
            "component connects nodes {n1} and {n2}, but the circuit has {} nodes",
            self.num_nodes
        );
        self.components.push(component);
    }

    /// Preprocess: Builds and factors the static Y matrix.
    /// Call this ONCE before audio processing starts.
    ///
    /// # Arguments
    /// * `source_conductance` - Output conductance of the input source at node 1,
    ///   in Siemens (the reciprocal of its resistance): 10.0 is a 0.1 Ohm source
    pub fn preprocess(&mut self, source_conductance: f32) {
        let n = self.num_nodes;
        self.source_conductance = source_conductance as f64;
        self.lu.fill(0.0);

        for comp in &self.components {
            let (n1, n2) = comp.nodes();
            let g = comp.get_conductance(self.dt) as f64;
            let (n1, n2) = (node_index(n1), node_index(n2));

            // Stamp Y matrix
            for node in [n1, n2].into_iter().flatten() {
                self.lu[node * n + node] += g;
            }
            if let (Some(n1), Some(n2)) = (n1, n2) {
                self.lu[n1 * n + n2] -= g;
                self.lu[n2 * n + n1] -= g;
            }
        }

        // Add source conductance for Node 1 (Input)
        if n >= 1 {
            self.lu[0] += self.source_conductance;
        }
        self.factor();
    }

    /// Replace Y, stored in `lu`, with its LU decomposition.
    fn factor(&mut self) {
        let n = self.num_nodes;
        for (row, source) in self.permutation.iter_mut().enumerate() {
            *source = row;
        }
        let largest = self.lu.iter().fold(0.0, |max: f64, g| max.max(g.abs()));

        for i in 0..n {
            let mut pivot = i;
            for row in (i + 1)..n {
                if self.lu[row * n + i].abs() > self.lu[pivot * n + i].abs() {
                    pivot = row;
                }
            }
            if pivot != i {
                for col in 0..n {
                    self.lu.swap(i * n + col, pivot * n + col);
                }
                self.permutation.swap(i, pivot);
            }

            // What is left of a floating node is only rounding error. Leave
            // its voltage at 0 instead of amplifying that.
            let pivot = self.lu[i * n + i];
            if pivot.abs() <= largest * 1e-14 {
                self.inverse_pivots[i] = 0.0;
                for row in (i + 1)..n {
                    self.lu[row * n + i] = 0.0;
                }
                continue;
            }
            self.inverse_pivots[i] = 1.0 / pivot;

            for row in (i + 1)..n {
                let factor = self.lu[row * n + i] * self.inverse_pivots[i];
                self.lu[row * n + i] = factor;
                for col in (i + 1)..n {
                    self.lu[row * n + col] -= factor * self.lu[i * n + col];
                }
            }
        }
    }

    /// Solve the linear system Y * nodes = J using the LU decomposition.
    #[inline]
    fn solve_linear_system(&mut self) {
        let n = self.num_nodes;

        // Forward substitution
        for i in 0..n {
            let row = &self.lu[i * n..i * n + i];
            let sum: f64 = row.iter().zip(&*self.nodes).map(|(l, v)| l * v).sum();
            self.nodes[i] = self.j[self.permutation[i]] - sum;
        }

        // Back substitution
        for i in (0..n).rev() {
            let row = &self.lu[i * n + i + 1..(i + 1) * n];
            let solved = &self.nodes[i + 1..];
            let sum: f64 = row.iter().zip(solved).map(|(u, v)| u * v).sum();
            self.nodes[i] = (self.nodes[i] - sum) * self.inverse_pivots[i];
        }
    }

    /// Process a single sample through the circuit.
    /// - `input_voltage`: Input voltage at node 1
    /// - `probe_node`: Node to read output voltage from (1-indexed)
    pub fn process(&mut self, input_voltage: f32, probe_node: usize) -> f32 {
        if self.num_nodes == 0 {
            return 0.0;
        }

        // Reset J vector
        self.j.fill(0.0);

        // Add input source (Norton equivalent at Node 1)
        self.j[0] = input_voltage as f64 * self.source_conductance;

        // Accumulate dynamic currents from components
        for comp in &self.components {
            let is = comp.get_current_source(self.dt) as f64;
            let (n1, n2) = comp.nodes();
            if let Some(n1) = node_index(n1) {
                self.j[n1] += is;
            }
            if let Some(n2) = node_index(n2) {
                self.j[n2] -= is;
            }
        }

        // Solve for voltages
        self.solve_linear_system();

        // Update component states
        let voltage = |node| node_index(node).map_or(0.0, |index| self.nodes[index] as f32);
        for comp in &mut self.components {
            let (n1, n2) = comp.nodes();
            comp.update_state(voltage(n1), voltage(n2), self.dt);
        }

        if probe_node == 0 || probe_node > self.num_nodes {
            return 0.0;
        }
        self.nodes[probe_node - 1] as f32
    }

    /// Process a buffer of samples.
    ///
    /// # Arguments
    /// * `input` - Input voltages at node 1
    /// * `output` - Receives the voltages at `probe_node`
    /// * `probe_node` - Node to read output voltage from (1-indexed)
    pub fn run(&mut self, input: &[f32], output: &mut [f32], probe_node: usize) {
        unsafe {
            no_denormals(|| {
                for (output, &input) in output.iter_mut().zip(input) {
                    *output = self.process(input, probe_node);
                }
            });
        }
    }

    /// Discharge all components, returning the circuit to its initial state.
    pub fn reset(&mut self) {
        for comp in &mut self.components {
            comp.reset();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const SAMPLE_RATE: f32 = 48_000.0;

    fn rms_gain(circuit: &mut Circuit, freq: f32, probe: usize) -> f32 {
        let (mut input_sum, mut output_sum) = (0.0, 0.0);
        for i in 0..48_000 {
            let input = (std::f32::consts::TAU * freq * i as f32 / SAMPLE_RATE).sin();
            let output = circuit.process(input, probe);
            if i >= 24_000 {
                input_sum += input * input;
                output_sum += output * output;
            }
        }
        (output_sum / input_sum).sqrt()
    }

    fn rc_lowpass() -> Circuit {
        // Cutoff 1 / (2 pi RC) = 159 Hz
        let mut circuit = Circuit::new(SAMPLE_RATE, 2);
        circuit.add_component(Box::new(Resistor::new(1, 2, 1000.0)));
        circuit.add_component(Box::new(Capacitor::new(2, 0, 1e-6)));
        circuit.preprocess(10.0);
        circuit
    }

    #[test]
    fn rc_lowpass_charges_to_the_input_voltage() {
        let mut circuit = rc_lowpass();
        // One time constant is 1 ms, or 48 samples.
        let output: Vec<f32> = (0..1000).map(|_| circuit.process(1.0, 2)).collect();
        assert!((output[47] - 0.632).abs() < 0.01, "{}", output[47]);
        assert!((output[999] - 1.0).abs() < 1e-3, "{}", output[999]);
    }

    #[test]
    fn rc_lowpass_is_3_db_down_at_the_cutoff() {
        let gain = rms_gain(&mut rc_lowpass(), 159.155, 2);
        assert!(
            (gain - std::f32::consts::FRAC_1_SQRT_2).abs() < 0.01,
            "{gain}"
        );
    }

    #[test]
    fn rl_lowpass_passes_dc_and_attenuates_highs() {
        // Cutoff R / (2 pi L) = 159 Hz
        let mut circuit = Circuit::new(SAMPLE_RATE, 2);
        circuit.add_component(Box::new(Inductor::new(1, 2, 1.0)));
        circuit.add_component(Box::new(Resistor::new(2, 0, 1000.0)));
        circuit.preprocess(10.0);
        let mut last = 0.0;
        for _ in 0..1000 {
            last = circuit.process(1.0, 2);
        }
        assert!((last - 1.0).abs() < 1e-3, "{last}");
        circuit.reset();
        assert!(
            (rms_gain(&mut circuit, 159.155, 2) - std::f32::consts::FRAC_1_SQRT_2).abs() < 0.01
        );
    }

    #[test]
    fn source_conductance_only_matters_under_load() {
        for conductance in [0.001, 1.0, 10.0] {
            let mut circuit = Circuit::new(SAMPLE_RATE, 1);
            circuit.add_component(Box::new(Resistor::new(1, 0, 1000.0)));
            circuit.preprocess(conductance);
            let expected = conductance / (conductance + 0.001);
            assert!((circuit.process(1.0, 1) - expected).abs() < 1e-5);
        }
    }

    #[test]
    fn floating_nodes_read_as_zero() {
        let mut circuit = Circuit::new(SAMPLE_RATE, 4);
        circuit.add_component(Box::new(Resistor::new(1, 0, 1000.0)));
        circuit.add_component(Box::new(Resistor::new(3, 4, 1000.0)));
        circuit.preprocess(10.0);
        assert!((circuit.process(1.0, 1) - 1.0).abs() < 1e-3);
        assert_eq!(circuit.process(1.0, 2), 0.0);
        assert_eq!(circuit.process(1.0, 4), 0.0);
    }

    #[test]
    fn reset_discharges_capacitors() {
        let mut circuit = rc_lowpass();
        let first = circuit.process(1.0, 2);
        for _ in 0..100 {
            circuit.process(1.0, 2);
        }
        circuit.reset();
        assert_eq!(circuit.process(1.0, 2), first);
    }
}
