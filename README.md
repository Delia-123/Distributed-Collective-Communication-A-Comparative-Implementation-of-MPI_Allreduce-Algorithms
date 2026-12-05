# MPI Allreduce in C

Every MPI rank holds a vector. How should the ranks add those vectors element by element so that every rank gets the full sum? This project implements two ways to move the data, **Reduce + Broadcast** and a **segmented ring**, and benchmarks both against the MPI library's native `MPI_Allreduce`.

On a multi-node run with 10 ranks, Reduce + Broadcast took **116 microseconds** for 10,000 floats per rank, while the ring took **430 microseconds**. At 500 million floats per rank (2 GB of input each), the order reversed. The ring finished in **4.83 s**, ahead of Reduce + Broadcast at **6.16 s** and native MPI at **6.47 s**.

## How the implementations work

| Method | How the sum reaches every rank |
| --- | --- |
| [Reduce + Broadcast](src/allreduce_reduce_bcast.c) | `MPI_Reduce` combines the vectors at rank 0. `MPI_Bcast` distributes that vector to every rank. The MPI library chooses how to carry out each collective. |
| [Ring pipeline](src/all_reduce_ring_pipeline.c) | Ranks form a logical ring. Each rank receives from its predecessor and sends to its successor. In each batch of up to P segments, P ranks take P - 1 steps to accumulate partial sums, then P - 1 more to circulate the completed segments. The final batch can be shorter. |
| Native MPI | A single `MPI_Allreduce` call computes the same sum and provides the library baseline. |

The ring specializes in single-precision addition on `MPI_COMM_WORLD`. It sends a small vector as one segment. For larger vectors, it selects segments of 8,192 or 32,768 floats (32 or 128 KiB).

## Benchmark results

The cluster run used Open MPI 4.1.4 and **10 ranks across multiple nodes**. Each time below is rank 0's mean elapsed time over 10 calls, in seconds. The driver uses an MPI barrier before each call and starts its timer after the barrier. **Ring speedup** is Reduce + Broadcast time divided by ring time. A value above 1 favors the ring. Bold marks the lowest time in each row.

| Floats per rank | Reduce + Broadcast (s) | Ring (s) | Native MPI (s) | Ring speedup |
| ---: | ---: | ---: | ---: | ---: |
| 10 | 0.000058 | 0.000020 | **0.000011** | 2.94x |
| 100 | 0.000027 | 0.000036 | **0.000017** | 0.74x |
| 1,000 | 0.000057 | 0.000123 | **0.000040** | 0.47x |
| 10,000 | **0.000116** | 0.000430 | 0.000122 | 0.27x |
| 100,000 | 0.001262 | 0.001224 | **0.001122** | 1.03x |
| 1,000,000 | 0.011850 | **0.009606** | 0.011283 | 1.23x |
| 10,000,000 | 0.102186 | 0.089393 | **0.078491** | 1.14x |
| 100,000,000 | 1.028346 | 0.980764 | **0.717852** | 1.05x |
| 200,000,000 | 1.874550 | 1.813511 | **1.436029** | 1.03x |
| 300,000,000 | 2.853434 | 2.845465 | **2.638202** | 1.00x |
| 400,000,000 | 3.927018 | **3.721920** | 4.341227 | 1.06x |
| 500,000,000 | 6.163698 | **4.832830** | 6.466779 | 1.28x |

Times and speedups are transcribed from the benchmark output. The program computes speedups before rounding the displayed times. [Full report, Figures 1 and 2 on page 8](Report.pdf)

**Where the ordering changes.** Reduce + Broadcast beat the ring at 100, 1,000 and 10,000 floats. At 100,000 floats the ring pulled just ahead, by 38 microseconds. Its lead varied across the larger sizes, from a near tie at 300 million to a 1.28x speedup at 500 million. Native MPI had the lowest mean time at 8 of the 12 sizes. These measurements vary the input size at a fixed rank count, so the crossover applies to this cluster configuration.

**Memory cost.** Both methods need a full input and output vector per rank. In the report's memory model, those two vectors account for about 763 MiB at 100 million floats. The ring allocates another 256 KiB for two segment buffers at that size. These figures describe the algorithm buffers. The benchmark driver also keeps copies for comparison, and the MPI runtime can allocate additional memory.

## Build and run

From the repository root, use an x86 MPI development environment with `mpicc` and `mpirun`. The cluster in the report provided the module `mpi/openmpi/4.1.4-gcc-4.8.5`.

```text
mpicc -std=gnu99 -include math.h src/main.c src/allreduce_reduce_bcast.c \
    src/all_reduce_ring_pipeline.c -o allreduce_bench -lm
mpirun -np 10 ./allreduce_bench
```

The [benchmark driver](src/main.c) sets the workload in `test_sizes` and the repetition count in `ite_per_size`. The default sweep covers eight sizes from 10 to 100 million floats per rank. For a quick local run, shorten the list before compiling. To run the four extended cases from the report, append 200, 300, 400 and 500 million to the list and rebuild. At the largest extended size, the native-baseline test allocates five full vectors, about 10 GB per rank before MPI overhead.

Rank `r` fills its vector with `r + 1`, so at 10 ranks every output element should equal **55**. Each rank checks both custom results against that sum. The printed `Result: OK` reflects rank 0's local check.
