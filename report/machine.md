# Test machine

Recorded on 2026-11-28, before `setup.sh` was run. Software versions (vLLM, torch, CUDA build, ...)
are in `environment.txt` next to this file.

## GPU: one MIG slice of an A100

| | |
|---|---|
| Physical GPU | NVIDIA A100-SXM4-40GB (Ampere, sm80), HBM2 |
| MIG profile | **3g.20gb**: one slice, the only GPU the container can see |
| Slice memory | 19,968 MiB (~19.5 GiB) |
| Slice SMs | **42** of the A100's 108 |
| Clocks | SM 1410 MHz (max, and the current clock), memory 1215 MHz |
| Power limit | 400 W, shared by the whole physical GPU (the other slices may be in use by other jobs) |
| Host link | PCIe Gen4 x16 |
| Driver | **550.90.07** (supports CUDA up to **12.4**) |
| CUDA toolkit | none installed; CUDA comes from the pip packages (vLLM's `cu129` build, see `setup.sh`) |

What the slice gets, compared with the full A100 40GB (theoretical peaks, from NVIDIA's specs):

| | Full A100 40GB | 3g.20gb slice |
|---|---|---|
| SMs | 108 | 42 (~39%) |
| BF16 dense tensor math | 312 TFLOPS | ~121 TFLOPS (42/108) |
| Memory | 40 GB | 20 GB (4 of 8 memory slices) |
| Memory bandwidth | ~1,555 GB/s | **~778 GB/s** (half) |
| L2 cache | 40 MB | 20 MB |

These are the numbers to use for the "predict before you measure" estimates in `writeup-notes.md`
(decode ≈ bandwidth-bound, prefill ≈ compute-bound).

Not visible from inside the container: other slices on the same GPU and what runs on them
(`nvidia-smi mig -lgi` gives "Insufficient Permissions"), and per-slice utilization and memory use in
`nvidia-smi --query-gpu` (shows "Insufficient Permissions" / N/A). Other jobs on the same physical
GPU share its power budget, which could add some noise between runs.

## Host

| | |
|---|---|
| CPU | 2x AMD EPYC 7742 (64 cores each, 2 threads per core: 256 logical CPUs, 8 NUMA nodes) |
| RAM | 1 TiB, no swap |
| CPU / RAM limits | none set on the container (cgroup) |
| `/dev/shm` | 1 GB |
| OS | Ubuntu 22.04.3 LTS in a Docker container, kernel 5.15.0-1062-nvidia |
| Storage | home directory on a shared network file system (Lustre); models are cached there |
| Python | system 3.11.6 (conda); the benchmark venv uses 3.12, installed by `uv` 0.11.7 |

## Raw `nvidia-smi` output

```
+-----------------------------------------------------------------------------------------+
| NVIDIA-SMI 550.90.07              Driver Version: 550.90.07      CUDA Version: 12.4     |
|-----------------------------------------+------------------------+----------------------+
| GPU  Name                 Persistence-M | Bus-Id          Disp.A | Volatile Uncorr. ECC |
| Fan  Temp   Perf          Pwr:Usage/Cap |           Memory-Usage | GPU-Util  Compute M. |
|                                         |                        |               MIG M. |
|=========================================+========================+======================|
|   0  NVIDIA A100-SXM4-40GB          On  |   00000000:90:00.0 Off |                   On |
| N/A   29C    P0             44W /  400W |                  N/A   |     N/A      Default |
|                                         |                        |              Enabled |
+-----------------------------------------+------------------------+----------------------+

+-----------------------------------------------------------------------------------------+
| MIG devices:                                                                            |
+------------------+----------------------------------+-----------+-----------------------+
| GPU  GI  CI  MIG |                     Memory-Usage |        Vol|      Shared           |
|      ID  ID  Dev |                       BAR1-Usage | SM     Unc| CE ENC DEC OFA JPG    |
|                  |                                  |        ECC|                       |
|==================+==================================+===========+=======================|
|  0    1   0   0  |              38MiB / 19968MiB    | 42      0 |  3   0    2    0    0 |
|                  |                 0MiB / 32767MiB  |           |                       |
+------------------+----------------------------------+-----------+-----------------------+
```
