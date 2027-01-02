//
// Licensed to the Apache Software Foundation (ASF) under one or more
// contributor license agreements.  See the NOTICE file distributed with
// this work for additional information regarding copyright ownership.
// The ASF licenses this file to You under the Apache License, Version 2.0
// (the "License"); you may not use this file except in compliance with
// the License.  You may obtain a copy of the License at
//
//    http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

// Device-independent circuit description and gate semantics.
//
// Everything here is plain Rust with no GPU dependency: what each gate
// *means* is defined once, and a device only has to implement the two
// primitives in `GateExecutor` to run any circuit.

use crate::error::{MahoutError, Result};
use std::f64::consts::{FRAC_1_SQRT_2, FRAC_PI_4};

/// A 2x2 complex matrix as row-major (re, im) pairs: m00, m01, m10, m11.
pub type Matrix2 = [f64; 8];

/// One gate of a circuit, exactly as recorded by the Python `CircuitIR`.
///
/// `qubits` lists controls first and targets last; `params` holds resolved
/// rotation angles in radians.
#[derive(Debug, Clone, PartialEq)]
pub struct GateOp {
    pub name: String,
    pub qubits: Vec<usize>,
    pub params: Vec<f64>,
}

impl GateOp {
    pub fn new(name: impl Into<String>, qubits: Vec<usize>, params: Vec<f64>) -> Self {
        Self {
            name: name.into(),
            qubits,
            params,
        }
    }
}

/// What a device actually executes. Every gate lowers to one of these.
#[derive(Debug, Clone, PartialEq)]
pub enum Primitive {
    /// Apply `matrix` to `target` where every qubit in `controls` is 1.
    Unitary {
        matrix: Matrix2,
        target: usize,
        controls: Vec<usize>,
    },
    /// Exchange `qubit1` and `qubit2` where every qubit in `controls` is 1.
    Swap {
        qubit1: usize,
        qubit2: usize,
        controls: Vec<usize>,
    },
}

const PAULI_X: Matrix2 = [0.0, 0.0, 1.0, 0.0, 1.0, 0.0, 0.0, 0.0];
const PAULI_Y: Matrix2 = [0.0, 0.0, 0.0, -1.0, 0.0, 1.0, 0.0, 0.0];
const PAULI_Z: Matrix2 = [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0, 0.0];
const HADAMARD: Matrix2 = [
    FRAC_1_SQRT_2,
    0.0,
    FRAC_1_SQRT_2,
    0.0,
    FRAC_1_SQRT_2,
    0.0,
    -FRAC_1_SQRT_2,
    0.0,
];
/// S = diag(1, i), the square root of Pauli-Z.
const S_GATE: Matrix2 = [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0];

fn t_gate() -> Matrix2 {
    [
        1.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        FRAC_PI_4.cos(),
        FRAC_PI_4.sin(),
    ]
}

/// T-dagger = diag(1, e^{-i*pi/4}), the inverse of the T gate.
fn tdg_gate() -> Matrix2 {
    [
        1.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        FRAC_PI_4.cos(),
        -FRAC_PI_4.sin(),
    ]
}

fn rx(angle: f64) -> Matrix2 {
    let (s, c) = (angle / 2.0).sin_cos();
    [c, 0.0, 0.0, -s, 0.0, -s, c, 0.0]
}

fn ry(angle: f64) -> Matrix2 {
    let (s, c) = (angle / 2.0).sin_cos();
    [c, 0.0, -s, 0.0, s, 0.0, c, 0.0]
}

fn rz(angle: f64) -> Matrix2 {
    let (s, c) = (angle / 2.0).sin_cos();
    [c, -s, 0.0, 0.0, 0.0, 0.0, c, s]
}

/// U(theta, phi, lambda), the convention Qiskit uses.
fn u_gate(theta: f64, phi: f64, lambda: f64) -> Matrix2 {
    let (s, c) = (theta / 2.0).sin_cos();
    [
        c,
        0.0,
        -lambda.cos() * s,
        -lambda.sin() * s,
        phi.cos() * s,
        phi.sin() * s,
        (phi + lambda).cos() * c,
        (phi + lambda).sin() * c,
    ]
}

fn expect(op: &GateOp, qubits: usize, params: usize) -> Result<()> {
    if op.qubits.len() != qubits {
        return Err(MahoutError::InvalidInput(format!(
            "Gate '{}' acts on {} qubit(s), got {}",
            op.name,
            qubits,
            op.qubits.len()
        )));
    }
    if op.params.len() != params {
        return Err(MahoutError::InvalidInput(format!(
            "Gate '{}' takes {} parameter(s), got {}",
            op.name,
            params,
            op.params.len()
        )));
    }
    Ok(())
}

fn unitary(op: &GateOp, matrix: Matrix2) -> Primitive {
    let (target, controls) = op
        .qubits
        .split_last()
        .expect("arity was checked before lowering");
    Primitive::Unitary {
        matrix,
        target: *target,
        controls: controls.to_vec(),
    }
}

/// Translate one gate into the primitive a device executes.
///
/// This is the single place that defines what each gate name means.
pub fn lower(op: &GateOp) -> Result<Primitive> {
    let primitive = match op.name.as_str() {
        "not" | "pauli_x" => {
            expect(op, 1, 0)?;
            unitary(op, PAULI_X)
        }
        "pauli_y" => {
            expect(op, 1, 0)?;
            unitary(op, PAULI_Y)
        }
        "pauli_z" => {
            expect(op, 1, 0)?;
            unitary(op, PAULI_Z)
        }
        "hadamard" => {
            expect(op, 1, 0)?;
            unitary(op, HADAMARD)
        }
        "t" => {
            expect(op, 1, 0)?;
            unitary(op, t_gate())
        }
        "s" => {
            expect(op, 1, 0)?;
            unitary(op, S_GATE)
        }
        "tdg" => {
            expect(op, 1, 0)?;
            unitary(op, tdg_gate())
        }
        "rx" => {
            expect(op, 1, 1)?;
            unitary(op, rx(op.params[0]))
        }
        "ry" => {
            expect(op, 1, 1)?;
            unitary(op, ry(op.params[0]))
        }
        "rz" => {
            expect(op, 1, 1)?;
            unitary(op, rz(op.params[0]))
        }
        "u" => {
            expect(op, 1, 3)?;
            unitary(op, u_gate(op.params[0], op.params[1], op.params[2]))
        }
        "cnot" => {
            expect(op, 2, 0)?;
            unitary(op, PAULI_X)
        }
        "cz" => {
            expect(op, 2, 0)?;
            unitary(op, PAULI_Z)
        }
        "toffoli" => {
            expect(op, 3, 0)?;
            unitary(op, PAULI_X)
        }
        "swap" => {
            expect(op, 2, 0)?;
            Primitive::Swap {
                qubit1: op.qubits[0],
                qubit2: op.qubits[1],
                controls: Vec::new(),
            }
        }
        "cswap" => {
            expect(op, 3, 0)?;
            Primitive::Swap {
                qubit1: op.qubits[1],
                qubit2: op.qubits[2],
                controls: vec![op.qubits[0]],
            }
        }
        other => {
            return Err(MahoutError::InvalidInput(format!(
                "Unknown gate '{}'",
                other
            )));
        }
    };
    Ok(primitive)
}

/// A device that can execute circuits.
///
/// A device implements the two primitives; `run` gives it every gate for
/// free. Adding a GPU platform means implementing this trait, not
/// re-deriving gate semantics.
pub trait GateExecutor {
    /// Apply a 2x2 `matrix` to `target`, conditioned on every control.
    fn apply_unitary(&mut self, matrix: &Matrix2, target: usize, controls: &[usize]) -> Result<()>;

    /// Swap two qubits, conditioned on every control.
    fn apply_swap(&mut self, qubit1: usize, qubit2: usize, controls: &[usize]) -> Result<()>;

    /// Execute a whole circuit in order.
    fn run(&mut self, ops: &[GateOp]) -> Result<()> {
        for op in ops {
            match lower(op)? {
                Primitive::Unitary {
                    matrix,
                    target,
                    controls,
                } => self.apply_unitary(&matrix, target, &controls)?,
                Primitive::Swap {
                    qubit1,
                    qubit2,
                    controls,
                } => self.apply_swap(qubit1, qubit2, &controls)?,
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn op(name: &str, qubits: &[usize], params: &[f64]) -> GateOp {
        GateOp::new(name, qubits.to_vec(), params.to_vec())
    }

    /// Check U * U^dagger == I for a row-major (re, im) 2x2 matrix.
    fn assert_unitary(m: &Matrix2) {
        let at = |row: usize, col: usize| (m[(row * 2 + col) * 2], m[(row * 2 + col) * 2 + 1]);
        for row in 0..2 {
            for other in 0..2 {
                let (mut re, mut im) = (0.0, 0.0);
                for col in 0..2 {
                    let (a_re, a_im) = at(row, col);
                    let (b_re, b_im) = at(other, col);
                    // a * conj(b)
                    re += a_re * b_re + a_im * b_im;
                    im += a_im * b_re - a_re * b_im;
                }
                let expected = if row == other { 1.0 } else { 0.0 };
                assert!((re - expected).abs() < 1e-12, "re mismatch in {:?}", m);
                assert!(im.abs() < 1e-12, "im mismatch in {:?}", m);
            }
        }
    }

    #[test]
    fn every_single_qubit_gate_is_unitary() {
        let gates = [
            op("not", &[0], &[]),
            op("pauli_x", &[0], &[]),
            op("pauli_y", &[0], &[]),
            op("pauli_z", &[0], &[]),
            op("hadamard", &[0], &[]),
            op("t", &[0], &[]),
            op("s", &[0], &[]),
            op("tdg", &[0], &[]),
            op("rx", &[0], &[0.37]),
            op("ry", &[0], &[-1.2]),
            op("rz", &[0], &[2.5]),
            op("u", &[0], &[0.3, 0.9, -1.2]),
        ];
        for gate in &gates {
            match lower(gate).unwrap() {
                Primitive::Unitary { matrix, .. } => assert_unitary(&matrix),
                other => panic!("expected a unitary for {}, got {:?}", gate.name, other),
            }
        }
    }

    #[test]
    fn controls_come_before_the_target() {
        assert_eq!(
            lower(&op("toffoli", &[3, 1, 0], &[])).unwrap(),
            Primitive::Unitary {
                matrix: PAULI_X,
                target: 0,
                controls: vec![3, 1],
            }
        );
        assert_eq!(
            lower(&op("cz", &[2, 5], &[])).unwrap(),
            Primitive::Unitary {
                matrix: PAULI_Z,
                target: 5,
                controls: vec![2],
            }
        );
    }

    #[test]
    fn cswap_controls_on_its_first_qubit() {
        assert_eq!(
            lower(&op("cswap", &[4, 1, 2], &[])).unwrap(),
            Primitive::Swap {
                qubit1: 1,
                qubit2: 2,
                controls: vec![4],
            }
        );
    }

    #[test]
    fn rz_matches_its_definition() {
        let angle = 0.8;
        let Primitive::Unitary { matrix, .. } = lower(&op("rz", &[0], &[angle])).unwrap() else {
            panic!("expected a unitary");
        };
        // diag(exp(-i a/2), exp(+i a/2))
        assert!((matrix[0] - (angle / 2.0).cos()).abs() < 1e-12);
        assert!((matrix[1] + (angle / 2.0).sin()).abs() < 1e-12);
        assert!((matrix[6] - (angle / 2.0).cos()).abs() < 1e-12);
        assert!((matrix[7] - (angle / 2.0).sin()).abs() < 1e-12);
    }

    #[test]
    fn bad_gates_are_rejected() {
        assert!(lower(&op("frobnicate", &[0], &[])).is_err());
        assert!(lower(&op("cnot", &[0], &[])).is_err());
        assert!(lower(&op("rx", &[0], &[])).is_err());
        assert!(lower(&op("hadamard", &[0], &[1.0])).is_err());
    }

    #[test]
    fn run_dispatches_every_gate_in_order() {
        #[derive(Default)]
        struct Recorder(Vec<String>);
        impl GateExecutor for Recorder {
            fn apply_unitary(
                &mut self,
                _matrix: &Matrix2,
                target: usize,
                controls: &[usize],
            ) -> Result<()> {
                self.0.push(format!("u{}{:?}", target, controls));
                Ok(())
            }
            fn apply_swap(&mut self, q1: usize, q2: usize, controls: &[usize]) -> Result<()> {
                self.0.push(format!("s{}{}{:?}", q1, q2, controls));
                Ok(())
            }
        }

        let mut recorder = Recorder::default();
        recorder
            .run(&[
                op("hadamard", &[0], &[]),
                op("cnot", &[0, 1], &[]),
                op("cswap", &[2, 0, 1], &[]),
            ])
            .unwrap();

        assert_eq!(recorder.0, vec!["u0[]", "u1[0]", "s01[2]"]);
    }
}
