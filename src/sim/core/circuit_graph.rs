use super::buffer_pool::BufferPool;
use super::node::{NodeId, SignalBuffer};
use crate::sim::components::CircuitComponent;

/// Edge in the circuit graph representing signal flow.
#[derive(Clone, Debug)]
pub struct Edge {
    /// Upstream node this edge reads from.
    pub source: NodeId,
    /// Downstream node this edge feeds into.
    pub dest: NodeId,
}

/// A node wrapping a circuit component.
pub struct Node {
    /// This node's identifier within the owning [`CircuitGraph`].
    pub id: NodeId,
    /// The wrapped component that does the actual signal processing.
    pub component: Box<dyn CircuitComponent>,
}

/// Feedback cluster — a group of nodes that all feed back into each other, and
/// so must be processed together, one sample at a time.
///
/// Components have state and can't be run repeatedly for the same sample, so
/// the loop is closed through a delay of one sample.
#[derive(Clone, Debug)]
pub struct ZdfCluster {
    /// Node IDs participating in this feedback cluster, in processing order.
    pub nodes: Vec<NodeId>,
    /// Unused, since the cluster isn't solved iteratively. Kept for
    /// compatibility.
    pub solver_max_iter: u32,
}

/// Compiled graph ready for block processing.
pub struct CompiledGraph {
    /// Topologically sorted execution order. The nodes of a feedback cluster
    /// are next to each other.
    pub execution_order: Vec<NodeId>,
    /// Feedback clusters, processed sample by sample.
    pub zdf_clusters: Vec<ZdfCluster>,
    /// Buffer assignment: node `i` uses buffer `buffer_assignments[i]`.
    pub buffer_assignments: Vec<usize>,
}

/// Directed graph connecting circuit components.
///
/// A node with several inputs receives their sum.
///
/// Builder pattern: `add_node()` → `connect()` → `compile()` → `process_block()`.
pub struct CircuitGraph {
    nodes: Vec<Node>,
    edges: Vec<Edge>,
    compiled: Option<CompiledGraph>,
    /// Predecessors of every node, and the steps to process them in.
    predecessors: Vec<Vec<NodeId>>,
    steps: Vec<Step>,
    /// One output buffer per node.
    buffer_pool: BufferPool,
    /// Mix of a node's inputs.
    mix: SignalBuffer,
    /// Every node's latest output sample, for closing feedback loops.
    latest: Vec<f32>,
    block_size: usize,
    sample_rate: f32,
}

/// Part of a compiled graph: a range of `CompiledGraph::execution_order` that
/// is either a single node or a feedback cluster.
struct Step {
    range: std::ops::Range<usize>,
    feedback: bool,
}

/// Tarjan's algorithm: groups the nodes of a graph into strongly connected
/// components, which are its feedback loops and its single nodes.
struct ComponentSearch<'a> {
    successors: &'a [Vec<NodeId>],
    /// Order of discovery, per node.
    order: Vec<Option<usize>>,
    /// Order of completion, per node.
    finished: Vec<usize>,
    finished_count: usize,
    on_stack: Vec<bool>,
    stack: Vec<NodeId>,
    count: usize,
    /// Found in reverse topological order.
    components: Vec<Vec<NodeId>>,
}

impl<'a> ComponentSearch<'a> {
    /// Find the components, sorted topologically.
    fn run(successors: &'a [Vec<NodeId>]) -> Vec<Vec<NodeId>> {
        let n = successors.len();
        let mut search = Self {
            successors,
            order: vec![None; n],
            finished: vec![0; n],
            finished_count: 0,
            on_stack: vec![false; n],
            stack: Vec::new(),
            count: 0,
            components: Vec::new(),
        };
        // Enter feedback loops where the signal does. Everything is visited
        // backwards, so that nodes added first also come first in the result.
        let mut has_source = vec![false; n];
        for &node in successors.iter().flatten() {
            has_source[node] = true;
        }
        let sources = (0..n).rev().filter(|&node| !has_source[node]);
        for node in sources.chain(0..n) {
            if search.order[node].is_none() {
                search.visit(node);
            }
        }
        search.components.reverse();
        search.components
    }

    /// Visit a node, returning the lowest order reachable from it.
    fn visit(&mut self, node: NodeId) -> usize {
        let order = self.count;
        let mut lowest = order;
        self.count += 1;
        self.order[node] = Some(order);
        self.on_stack[node] = true;
        self.stack.push(node);

        for &next in self.successors[node].iter().rev() {
            match self.order[next] {
                None => lowest = lowest.min(self.visit(next)),
                Some(other) if self.on_stack[next] => lowest = lowest.min(other),
                Some(_) => {}
            }
        }
        self.finished[node] = self.finished_count;
        self.finished_count += 1;

        if lowest == order {
            // Everything found since `node` belongs to its component. Sorted
            // by completion, each node comes after those that feed it, except
            // for the connections that close the loop.
            let start = self.stack.iter().rposition(|&n| n == node).unwrap_or(0);
            let mut component = self.stack.split_off(start);
            component.sort_by_key(|&member| std::cmp::Reverse(self.finished[member]));
            for &member in &component {
                self.on_stack[member] = false;
            }
            self.components.push(component);
        }
        lowest
    }
}

impl CircuitGraph {
    /// Create an empty graph for the given block size and sample rate.
    ///
    /// # Panics
    /// Panics if `block_size` is 0 or above
    /// [`MAX_BLOCK_SIZE`](super::node::MAX_BLOCK_SIZE).
    pub fn new(block_size: usize, sample_rate: f32) -> Self {
        assert!(block_size > 0, "block size must not be 0");
        Self {
            nodes: Vec::new(),
            edges: Vec::new(),
            compiled: None,
            predecessors: Vec::new(),
            steps: Vec::new(),
            buffer_pool: BufferPool::new(0, block_size),
            mix: SignalBuffer::new(),
            latest: Vec::new(),
            block_size,
            sample_rate,
        }
    }

    /// Add a component node. Returns its NodeId.
    pub fn add_node(&mut self, mut component: Box<dyn CircuitComponent>) -> NodeId {
        let id = self.nodes.len();
        component.prepare(self.sample_rate);
        self.nodes.push(Node { id, component });
        self.compiled = None; // invalidate
        id
    }

    /// Connect source node's output to dest node's input.
    pub fn connect(&mut self, source: NodeId, dest: NodeId) {
        assert!(source < self.nodes.len(), "invalid source node");
        assert!(dest < self.nodes.len(), "invalid dest node");
        self.edges.push(Edge { source, dest });
        self.compiled = None;
    }

    /// Compile the graph: topological sort, feedback detection, buffer allocation.
    pub fn compile(&mut self) -> Result<(), GraphError> {
        let n = self.nodes.len();
        let mut successors: Vec<Vec<NodeId>> = vec![Vec::new(); n];
        self.predecessors = vec![Vec::new(); n];
        for edge in &self.edges {
            successors[edge.source].push(edge.dest);
            self.predecessors[edge.dest].push(edge.source);
        }

        let mut execution_order = Vec::with_capacity(n);
        let mut zdf_clusters = Vec::new();
        self.steps.clear();
        for nodes in ComponentSearch::run(&successors) {
            let feedback = nodes.len() > 1 || successors[nodes[0]].contains(&nodes[0]);
            let start = execution_order.len();
            execution_order.extend_from_slice(&nodes);
            self.steps.push(Step {
                range: start..execution_order.len(),
                feedback,
            });
            if feedback {
                zdf_clusters.push(ZdfCluster {
                    nodes,
                    solver_max_iter: 4,
                });
            }
        }

        self.buffer_pool = BufferPool::new(n, self.block_size);
        self.mix.resize(self.block_size);
        self.latest = vec![0.0; n];

        self.compiled = Some(CompiledGraph {
            execution_order,
            zdf_clusters,
            buffer_assignments: (0..n).collect(),
        });

        Ok(())
    }

    /// Process a block of audio of any length through the compiled graph,
    /// compiling it first if needed.
    ///
    /// `input` is fed to the first node in execution order, `output` is read
    /// from the last one.
    pub fn process_block(&mut self, input: &[f32], output: &mut [f32]) {
        if self.compiled.is_none() && self.compile().is_err() {
            output.fill(0.0);
            return;
        }

        let len = input.len().min(output.len());
        if self.nodes.is_empty() {
            output[..len].copy_from_slice(&input[..len]);
            return;
        }
        for (input, output) in input[..len]
            .chunks(self.block_size)
            .zip(output[..len].chunks_mut(self.block_size))
        {
            self.process_chunk(input, output);
        }
    }

    /// Process at most `block_size` samples through a graph that is compiled
    /// and not empty.
    fn process_chunk(&mut self, input: &[f32], output: &mut [f32]) {
        let Some(compiled) = &self.compiled else {
            return;
        };
        let len = input.len();
        let order = &compiled.execution_order;

        for step in &self.steps {
            if step.feedback {
                for (i, &sample) in input.iter().enumerate() {
                    for index in step.range.clone() {
                        let node = order[index];
                        let mut sum = if index == 0 { sample } else { 0.0 };
                        for &source in &self.predecessors[node] {
                            // Nodes in this loop haven't filled their buffers.
                            sum += if order[step.range.clone()].contains(&source) {
                                self.latest[source]
                            } else {
                                self.buffer_pool.get(source).as_slice()[i]
                            };
                        }
                        let mut result = [0.0];
                        self.nodes[node]
                            .component
                            .process_block(&[sum], &mut result);
                        self.latest[node] = result[0];
                        self.buffer_pool.get_mut(node).as_mut_slice()[i] = result[0];
                    }
                }
            } else {
                let node = order[step.range.start];
                let mix = &mut self.mix.as_mut_slice()[..len];
                if step.range.start == 0 {
                    mix.copy_from_slice(input);
                } else {
                    mix.fill(0.0);
                }
                for &source in &self.predecessors[node] {
                    let samples = self.buffer_pool.get(source).as_slice();
                    for (sum, sample) in mix.iter_mut().zip(samples) {
                        *sum += sample;
                    }
                }
                self.nodes[node].component.process_block(
                    mix,
                    &mut self.buffer_pool.get_mut(node).as_mut_slice()[..len],
                );
            }
        }

        let last = order[order.len() - 1];
        output.copy_from_slice(&self.buffer_pool.get(last).as_slice()[..len]);
    }

    /// Get the number of nodes in the graph.
    pub fn node_count(&self) -> usize {
        self.nodes.len()
    }

    /// Check if the graph has been compiled.
    pub fn is_compiled(&self) -> bool {
        self.compiled.is_some()
    }
}

/// Errors that can occur while building or compiling a [`CircuitGraph`].
#[derive(Debug)]
pub enum GraphError {
    /// The graph contains a feedback cycle that wasn't resolved into a
    /// [`ZdfCluster`] (should not occur via the normal `compile()` path,
    /// which detects and clusters cycles automatically).
    CycleDetected,
    /// An edge or lookup referenced a node ID that doesn't exist in the graph.
    InvalidNode(NodeId),
}

impl std::fmt::Display for GraphError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            GraphError::CycleDetected => write!(f, "cycle detected in circuit graph"),
            GraphError::InvalidNode(id) => write!(f, "invalid node id: {id}"),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Simple pass-through component for testing.
    struct PassThrough {
        gain: f32,
    }

    impl CircuitComponent for PassThrough {
        fn prepare(&mut self, _sample_rate: f32) {}
        fn process_block(&mut self, input: &[f32], output: &mut [f32]) {
            for i in 0..input.len().min(output.len()) {
                output[i] = input[i] * self.gain;
            }
        }
        fn update_parameters(&mut self) {}
    }

    #[test]
    fn test_single_node() {
        let mut graph = CircuitGraph::new(64, 44100.0);
        let _n = graph.add_node(Box::new(PassThrough { gain: 2.0 }));
        graph.compile().unwrap();

        let input = [1.0f32; 64];
        let mut output = [0.0f32; 64];
        graph.process_block(&input, &mut output);

        for &s in &output {
            assert!((s - 2.0).abs() < 1e-6, "expected 2.0, got {s}");
        }
    }

    #[test]
    fn test_chain() {
        let mut graph = CircuitGraph::new(32, 44100.0);
        let n0 = graph.add_node(Box::new(PassThrough { gain: 2.0 }));
        let n1 = graph.add_node(Box::new(PassThrough { gain: 3.0 }));
        graph.connect(n0, n1);
        graph.compile().unwrap();

        let input = [1.0f32; 32];
        let mut output = [0.0f32; 32];
        graph.process_block(&input, &mut output);

        for &s in &output {
            assert!((s - 6.0).abs() < 1e-5, "expected 6.0, got {s}");
        }
    }

    #[test]
    fn test_topological_sort() {
        let mut graph = CircuitGraph::new(16, 44100.0);
        let n0 = graph.add_node(Box::new(PassThrough { gain: 1.0 }));
        let n1 = graph.add_node(Box::new(PassThrough { gain: 1.0 }));
        let n2 = graph.add_node(Box::new(PassThrough { gain: 1.0 }));
        graph.connect(n0, n1);
        graph.connect(n1, n2);
        graph.compile().unwrap();

        let compiled = graph.compiled.as_ref().unwrap();
        // n0 must come before n1, n1 before n2
        let pos = |id: NodeId| {
            compiled
                .execution_order
                .iter()
                .position(|&n| n == id)
                .unwrap()
        };
        assert!(pos(n0) < pos(n1));
        assert!(pos(n1) < pos(n2));
    }

    #[test]
    fn test_cycle_detection() {
        let mut graph = CircuitGraph::new(16, 44100.0);
        let n0 = graph.add_node(Box::new(PassThrough { gain: 1.0 }));
        let n1 = graph.add_node(Box::new(PassThrough { gain: 1.0 }));
        graph.connect(n0, n1);
        graph.connect(n1, n0); // creates cycle

        graph.compile().unwrap();
        let compiled = graph.compiled.as_ref().unwrap();
        assert!(
            !compiled.zdf_clusters.is_empty(),
            "should detect ZDF cluster"
        );
    }

    /// Outputs the sum of its input and its own previous outputs.
    struct Accumulator(f32);

    impl CircuitComponent for Accumulator {
        fn prepare(&mut self, _sample_rate: f32) {}
        fn process_block(&mut self, input: &[f32], output: &mut [f32]) {
            for (x, y) in input.iter().zip(output) {
                self.0 += x;
                *y = self.0;
            }
        }
        fn update_parameters(&mut self) {}
    }

    #[test]
    fn inputs_are_summed() {
        let mut graph = CircuitGraph::new(16, 44100.0);
        let [split, a, b, join] =
            [1.0, 2.0, 3.0, 10.0].map(|gain| graph.add_node(Box::new(PassThrough { gain })));
        for (source, dest) in [(split, a), (split, b), (a, join), (b, join)] {
            graph.connect(source, dest);
        }
        let mut output = [0.0; 40]; // longer than a block
        graph.process_block(&[1.0; 40], &mut output);
        assert_eq!(output, [50.0; 40]);
    }

    #[test]
    fn feedback_runs_each_sample_once_and_feeds_what_follows() {
        // in -> a -> b -> after, with b fed back into a at half its level.
        for block_size in [1, 5, 16] {
            let mut graph = CircuitGraph::new(block_size, 44100.0);
            let after = graph.add_node(Box::new(PassThrough { gain: 2.0 }));
            let input = graph.add_node(Box::new(PassThrough { gain: 1.0 }));
            let a = graph.add_node(Box::new(PassThrough { gain: 1.0 }));
            let b = graph.add_node(Box::new(PassThrough { gain: 0.5 }));
            for (source, dest) in [(input, a), (a, b), (b, a), (b, after)] {
                graph.connect(source, dest);
            }
            let mut impulse = [0.0; 16];
            impulse[0] = 1.0;
            let mut output = [0.0; 16];
            graph.process_block(&impulse, &mut output);
            for (i, y) in output.iter().enumerate() {
                assert_eq!(*y, 0.5f32.powi(i as i32), "sample {i}");
            }
        }
    }

    #[test]
    fn components_with_state_advance_once_per_sample_in_a_loop() {
        let mut graph = CircuitGraph::new(8, 44100.0);
        let sum = graph.add_node(Box::new(Accumulator(0.0)));
        let mute = graph.add_node(Box::new(PassThrough { gain: 0.0 }));
        let after = graph.add_node(Box::new(PassThrough { gain: 1.0 }));
        for (source, dest) in [(sum, mute), (mute, sum), (sum, after)] {
            graph.connect(source, dest);
        }
        let mut output = [0.0; 8];
        graph.process_block(&[1.0; 8], &mut output);
        assert_eq!(output, [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]);
    }

    #[test]
    fn test_empty_graph() {
        let mut graph = CircuitGraph::new(16, 44100.0);
        graph.compile().unwrap();

        let input = [1.0f32; 16];
        let mut output = [0.0f32; 16];
        graph.process_block(&input, &mut output);

        // Empty graph: input passes through
        for i in 0..16 {
            assert_eq!(output[i], input[i]);
        }
    }
}
