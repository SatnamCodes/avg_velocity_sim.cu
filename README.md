# GPU Electron Velocity Simulation with NVIDIA Thrust

## Overview

This project simulates electron velocities on a GPU using NVIDIA Thrust. It generates a large number of random velocities from a normal distribution, computes the average velocity, and shows that the average approaches zero as the particle count increases.

The goal is to demonstrate a core statistical equilibrium idea in a simple, reproducible CUDA C++ program.

## How it works

The program treats each element in a GPU vector as one electron velocity sample.

1. Create a velocity array on the GPU.
2. Fill it with normally distributed random values.
3. Reduce all values to compute the mean velocity.
4. Count how many velocities are positive and negative.
5. Extract minimum and maximum values to inspect the sampled range.

As the number of samples grows, positive and negative fluctuations cancel out more effectively, so the mean tends toward zero.

## Implementation details

- Uses `thrust::device_vector<float>` to keep velocity data on the GPU.
- Uses `thrust::transform` with a custom functor to generate random values per index.
- Uses `thrust::normal_distribution<float>` to approximate a realistic spread of velocities.
- Uses `thrust::reduce` to compute the total sum, then divides by `N` for the average.
- Uses `thrust::count_if` with sign predicates to count positive and negative velocities.
- Uses `thrust::min_element` and `thrust::max_element` to analyze the sampled velocity range.

## Results

The program was run for the following particle counts:

- 1e3
- 1e4
- 1e5
- 1e6
- 1e7
- 1e8

| N | Average velocity | Relative error | Positive count | Negative count |
|---|---:|---:|---:|---:|
| 1e3 | 49555.8 | 0.0495558 | 526 | 474 |
| 1e4 | -11169.9 | 0.0111699 | 5007 | 4993 |
| 1e5 | -5772.88 | 0.00577288 | 49956 | 50044 |
| 1e6 | -602.435 | 0.000602435 | 500323 | 499677 |
| 1e7 | -351.51 | 0.00035151 | 4999198 | 5000802 |
| 1e8 | -35.2553 | 3.52553e-05 | 49996145 | 50003850 |

## Observations

- The average velocity approaches zero as `N` increases.
- The relative error decreases for larger sample sizes.
- Positive and negative counts move closer to a near 50/50 split.

This behavior is consistent with statistical equilibrium:

$$
\langle v \rangle = \frac{1}{N}\sum_{i=1}^{N} v_i \approx 0
$$

In equilibrium, random thermal motion has no preferred direction, so the mean velocity tends to zero.

## Limitations

- The model uses a Gaussian approximation instead of a full Maxwell Boltzmann velocity model.
- There is no time evolution, so particles do not move or collide.
- The simulation is one dimensional, while physical electron motion is three dimensional.
- No electric field or drift term is included.
- Velocity scaling is arbitrary and chosen for numerical visibility.
- Results depend on pseudo random number generation and its statistical quality.

## How to run

### Prerequisites

- NVIDIA GPU with CUDA support
- CUDA Toolkit installed (`nvcc` available)

### Build

```bash
nvcc -O2 avg_sim.cu -o avg_sim
```

### Run

```bash
./avg_sim
```

### Changing N

The current source sets `N` directly in `avg_sim.cu`. To test other particle counts, update the `N` value, rebuild, and run again.
