# CMPE 258 - Homework 1 (Excellent Option)

## Overview

This project evaluates the performance difference between traditional FP32 matrix multiplication on CUDA cores and TF32-enabled matrix multiplication on Tensor Cores.

The experiment is implemented using:

* **PyTorch** (high-level benchmarking)
* **CUDA C++ with cuBLAS** (low-level benchmarking)

The goal is to measure latency, throughput, and scalability across different matrix sizes.

---

## Objectives

* Compare:

  * FP32 (CUDA cores baseline)
  * TF32 (Tensor Core acceleration)
* Benchmark performance using:

  * PyTorch
  * cuBLAS (`cublasSgemm` vs `cublasGemmEx`)
* Sweep multiple matrix sizes
* Measure:

  * Latency (ms)
  * Throughput (TFLOPS)
* Analyze performance trends

---

## Environment

* GPU: NVIDIA A100 (Colab Pro)
* CUDA: 12.x
* PyTorch: 2.x

---

## Implementation

### 1. PyTorch Benchmark

* FP32 baseline:

  * `torch.backends.cuda.matmul.allow_tf32 = False`
* Tensor Core path:

  * `torch.backends.cuda.matmul.allow_tf32 = True`
* Uses:

  * Warm-up iterations
  * `torch.cuda.Event` for timing
  * `torch.cuda.synchronize()`

### 2. cuBLAS Benchmark

* FP32 baseline:

  * `cublasSgemm`
* Tensor Core path:

  * `cublasGemmEx` with TF32
* Uses:

  * CUDA events for timing
  * Warm-up iterations
  * Multiple matrix sizes

---

## Results

### Key Observations

* TF32 achieves **~6–8× higher throughput** than FP32
* FP32 peaks at ~19 TFLOPS
* TF32 reaches ~140+ TFLOPS on A100
* Performance gains increase with matrix size
* Small matrices show limited speedup due to overhead

### PyTorch vs cuBLAS

* Results are consistent across both implementations
* Confirms PyTorch uses optimized cuBLAS/cuBLASLt internally

---

## Plots

### Latency vs Matrix Size

* TF32 shows significantly lower latency at larger sizes

### Throughput vs Matrix Size

* Tensor Cores provide much higher compute throughput

---

## How to Run

### PyTorch

Run the notebook:

```
pytorch_benchmark.ipynb
```

### cuBLAS

Compile:

```
nvcc -O3 cublas_bench_both.cu -lcublas -o cublas_bench_both
```

Run:

```
./cublas_bench_both
```

---

## Conclusion

Tensor Core acceleration using TF32 provides substantial performance improvements for matrix multiplication workloads. This makes it highly beneficial for deep learning applications where large matrix operations dominate computation.

---

## Submission by:

Kenil Himmatbhai Vaghasiya