#
# Licensed to the Apache Software Foundation (ASF) under one or more
# contributor license agreements.  See the NOTICE file distributed with
# this work for additional information regarding copyright ownership.
# The ASF licenses this file to You under the Apache License, Version 2.0
# (the "License"); you may not use this file except in compliance with
# the License.  You may obtain a copy of the License at
#
#    http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

# Example of implementing Quantum Teleportation using QuMat
from qumat import Circuit


def teleport(quantum_computer):
    """Teleport the state of qubit 0 (sender) to qubit 2 (receiver).

    Qubits 1 and 2 must start in |0>. In the textbook protocol, the sender
    measures qubits 0 and 1 and sends the two classical bits to the receiver,
    who uses them to choose the corrections. QuMat measures only at the end of
    a circuit, so controlled gates apply the same corrections here. The state
    that arrives on qubit 2 is the same in both cases.
    """
    # Step 1: Create entanglement between qubits 1 and 2
    quantum_computer.apply_hadamard_gate(1)
    quantum_computer.apply_cnot_gate(1, 2)

    # Step 2: Rotate qubits 0 and 1 into the Bell basis
    quantum_computer.apply_cnot_gate(0, 1)
    quantum_computer.apply_hadamard_gate(0)

    # Step 3: Correct qubit 2: X if qubit 1 is 1, Z if qubit 0 is 1
    quantum_computer.apply_cnot_gate(1, 2)
    quantum_computer.apply_cz_gate(0, 2)


def main():
    # Initialize your QuMat quantum computer with the chosen backend
    backend_config = {
        "backend_name": "qiskit",
        "backend_options": {
            "simulator_type": "qasm_simulator",
            "shots": 1000,
        },
    }
    quantum_computer = Circuit(backend_config)

    # Create an empty circuit with 3 qubits: one for the state to be teleported,
    # and two for entanglement
    quantum_computer.create_empty_circuit(3)

    # Prepare the state to be teleported on qubit 0
    theta, phi = 1.2, 0.7  # Any angles work
    quantum_computer.apply_ry_gate(0, theta)
    quantum_computer.apply_rz_gate(0, phi)

    teleport(quantum_computer)

    # Check the result: undo the preparation on qubit 2. If the state arrived,
    # this takes qubit 2 back to |0>.
    quantum_computer.apply_rz_gate(2, -phi)
    quantum_computer.apply_ry_gate(2, -theta)

    # execute_circuit() measures every qubit. Qubit 2 is the leftmost bit.
    results = quantum_computer.execute_circuit()
    received = sum(shots for bits, shots in results.items() if bits[0] == "0")

    print("Measurement results:", results)
    print(f"State received in {received} of {sum(results.values())} shots")


if __name__ == "__main__":
    main()
