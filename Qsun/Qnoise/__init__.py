# -*- coding: utf-8 -*-
"""
Created on Thursday Dec 03, 2026

Qsun.Qnoise: noise models, noisy simulation and error mitigation
    Qchannels     : Kraus channels (bit/phase flip, Pauli, depolarizing, amplitude/phase damping,
                    thermal relaxation T1/T2, coherent errors, composition)
    Qnoise_model  : NoiseModel (errors after gates, readout errors), apply_channel
    Qtrajectory   : run_trajectories (state vectors, Monte Carlo average; also Qubit(n, noise=model))
    Qdensity      : density_matrix (exact replay of a circuit with noise), DensityMatrix
    Qreadout      : readout errors, noisy sampling, readout-error mitigation
    Qmitigation   : zero-noise extrapolation
"""
from Qsun.Qnoise.Qchannels import (Channel, bit_flip, phase_flip, bit_phase_flip, pauli_channel, depolarizing,
                                   amplitude_damping, phase_damping, thermal_relaxation, unitary_error,
                                   coherent_rotation, compose)
from Qsun.Qnoise.Qnoise_model import NoiseModel, apply_channel
from Qsun.Qnoise.Qtrajectory import run_trajectories
from Qsun.Qnoise.Qdensity import density_matrix, DensityMatrix, gate_matrix
from Qsun.Qnoise.Qreadout import (apply_readout_error, measure_noisy, mitigate_readout, counts_to_probabilities)
from Qsun.Qnoise.Qmitigation import zero_noise_extrapolation, extrapolate
