# Linked List Square Root Benchmark

A C program that benchmarks **serial vs. OpenMP parallel** computation of the sum
of square roots across a heap-allocated singly linked list. The same source file
compiles into either a serial or parallel binary depending on whether OpenMP is
enabled at compile time.

---

## Table of Contents

- [Overview](#overview)
- [Features](#features)
- [Requirements](#requirements)
- [Building](#building)
- [Usage](#usage)
- [How It Works](#how-it-works)
- [Cache Behavior & Limitations](#cache-behavior--limitations)
- [Performance Results](#performance-results)
- [Example Output](#example-output)
- [Project Structure](#project-structure)
- [License](#license)

---

## Overview

This project demonstrates how OpenMP **task parallelism with task reduction** can
be applied to a data structure (linked list) that does not support random access.
Because a linked list must be walked sequentially to find chunk boundaries, a
single thread divides the list into equal-sized chunks and spawns one task per
chunk. Worker threads then process chunks concurrently.

---

## Features

- Single source file — serial and parallel paths selected at compile time via `#ifdef _OPENMP`
- OpenMP task-based parallelism with `task_reduction` for lock-free summation
- High-resolution monotonic timing (`clock_gettime`) for accurate benchmarking
- Clean memory management — every node is freed before exit

---

## Requirements

| Tool | Minimum version |
|------|----------------|
| GCC (or Clang) | GCC 9+ / Clang 10+ |
| OpenMP | 4.5+ (for `task_reduction`) |
| POSIX-compatible OS | Linux, macOS |

> **Note:** `task_reduction` was introduced in OpenMP 4.5. GCC 9+ and Clang 10+
> support it. On macOS, Clang requires `libomp` via Homebrew (`brew install libomp`).

---

## Building

### Serial build
```bash
gcc -O2 -o sqrt_serial main.c -lm
```

### Parallel build (OpenMP)
```bash
gcc -O2 -fopenmp -o sqrt_parallel main.c -lm
```

### Using Make (optional)
```bash
make serial      # builds sqrt_serial
make parallel    # builds sqrt_parallel
make all         # builds both
make clean       # removes binaries
```

---

## Usage

```
./sqrt_serial   <N>
./sqrt_parallel <N>
```

| Argument | Description |
|----------|-------------|
| `N` | Number of nodes in the linked list (e.g. `1000000`) |

### Control thread count (parallel build only)
```bash
OMP_NUM_THREADS=8 ./sqrt_parallel 10000000
```

---

## How It Works

### Serial path (`#ifndef _OPENMP`)
1. A linked list of **N** nodes is built with random `double` values in `[0, 1]`.
2. The list is traversed once, accumulating `sum += sqrt(node->value)`.
3. Elapsed time is printed.

### Parallel path (`#else`)
1. The same list is built.
2. The list is divided into chunks of size `⌊N / nthreads⌋`.
3. A single OpenMP thread walks the list to find chunk boundaries and **spawns
   one task per chunk** inside a `taskgroup task_reduction(+:sum)` region.
4. Worker threads execute tasks concurrently; OpenMP merges partial sums
   automatically at the `taskgroup` barrier.
5. Elapsed time is printed.

```
List:  [n0] -> [n1] -> [n2] -> ... -> [nN-1]
        |___ task 0 ___|___ task 1 ___|___ task 2 ___|  ...
```

---

## Cache Behavior & Limitations

### Why linked lists are cache-unfriendly

Each node is a **separate `malloc` allocation**, meaning nodes are scattered at
arbitrary addresses across the heap. When a thread accesses `node->value`, the
CPU fetches that cache line from RAM. By the time the next node is reached via
`node->next`, it almost certainly lives in a **completely different cache line**
— so every pointer dereference risks a **cache miss**.

```
Array  (cache friendly):   [v0][v1][v2][v3][v4]...   ← contiguous, prefetchable
Linked list (not):         [v0]...[v3]...[v1]...[v4] ← pointer chase, random addresses
```

Modern CPUs use **hardware prefetchers** that detect sequential or strided memory
patterns and load data before it is needed. Pointer-chasing in a linked list
defeats the prefetcher entirely, resulting in stalls of **100–300 cycles per node**
on a cache miss vs. ~4 cycles for an L1 hit.

### Impact on parallel scaling

This directly limits how much parallelism helps:

- **Memory bandwidth becomes the bottleneck.** All cores share the same memory
  bus. Once the bus is saturated, additional threads stall waiting for RAM rather
  than doing useful work.
- **The serial fraction is large.** The list must be walked by a single thread
  first to partition it into chunks. For small N this dominates — Amdahl's Law
  caps the theoretical maximum speedup hard.
- **Task overhead is non-trivial.** For small N, spawning and synchronising OpenMP
  tasks costs more than the actual computation, making the parallel version
  *slower* than serial at low node counts.
- **False sharing is possible.** If nodes happen to be allocated near each other,
  multiple threads writing to adjacent memory can invalidate each other's cache
  lines, adding contention.

> **Key takeaway:** linked lists are a deliberately difficult case for
> parallelism. An array-based version of the same benchmark would show near-ideal
> speedup. The poor scaling here is a property of the data structure, not the
> OpenMP implementation.

---

## Performance Results

Benchmarks were run across list sizes from 10,000 to 100,000,000 nodes with
thread counts from 1 to 128 (powers of two).

### Speedup vs Number of Threads

![Speedup vs Number of Threads](speedup.png)

All real data lines sit essentially **flat near 1×** regardless of thread count,
while the dashed ideal line climbs to 128× at 128 threads. This confirms the
cache-miss / memory-bandwidth bottleneck — adding more threads does not help
because all threads are stalling on RAM latency, not compute. No list size
benefits meaningfully from parallelism.

### Parallel Time vs Number of Threads

![Parallel Time vs Number of Threads](para.png)

Several important observations from the log-log plot:

| Observation | Explanation |
|---|---|
| Small sizes (10k, 100k) **get slower** after ~8 threads | Task creation overhead exceeds the compute saved |
| Medium sizes (1M, 10M) show a **slight dip then plateau** | Brief bandwidth gain quickly hits the memory wall |
| Large size (100M) barely improves at all | Fully memory-bandwidth bound from thread 1 |
| All curves flatten or rise past ~16–32 threads | No free compute left; contention and overhead dominate |

The log scale on both axes makes it clear that even the best case (1M nodes,
~8 threads) achieves only a modest reduction in time — far from the linear
improvement seen with compute-bound, cache-friendly workloads.

### Why the results still have value

Even though speedup is poor, this benchmark is useful for:

- Demonstrating the real cost of **pointer-chasing memory access patterns**
- Showing how **Amdahl's Law** limits gains when the serial setup phase is large
- Illustrating that **task granularity matters** — too many small tasks add more
  overhead than they save
- Providing a baseline to compare against a **memory-pool or array-based**
  redesign of the same algorithm

---

## Example Output

```
# Serial  (N = 10,000,000)
Serial time: 0.412800
Sum of square roots is: 3333089.472156

# Parallel  (N = 10,000,000, 8 threads)
Parallel time: 0.347210
Sum of square roots is: 3333089.472156
```

> Note: parallel time may be *higher* than serial for memory-bound workloads
> due to task overhead and cache contention — this is expected and explained
> in the Cache Behavior section above.

---

## Project Structure

```
.
├── main.c        # Single-source serial/parallel implementation
├── speedup.png   # Speedup vs threads chart
├── para.png      # Parallel time vs threads chart
└── README.md     # This file
```

---

## License

This project is released under the [MIT License](LICENSE).