# GPUPhysBench

A benchmark of 50 GPU physics-simulation tasks. This README explains how to
run the evaluation, using **Claude Code** with **Claude Opus 5** as the example.

Each task lives in `benchmark/<name>/`:

| Path | Contents |
| --- | --- |
| `prompt.txt` | the task handed to the agent |
| `gen/` | the skeleton the agent starts from (`<name>_gen.cu`, `xmake.lua`) |
| `ref/` | the reference implementation (`<name>_ref.cu`, `xmake.lua`) |
| `run_<name>.py` | inputs and driver for one compiled module |
| `hidden_run_<name>.py` | the same driver on hidden inputs, never shown to the agent |
| `eval_<name>.py` | times both modules and compares their outputs |

The evaluation scripts are in `script/`:

| Script | Purpose |
| --- | --- |
| `eval_single_harness.py` | run the agent on one benchmark and score it |
| `eval_multi_harness.py` | run a list of benchmarks from a JSON config |
| `build_ref.py` | build the reference kernels |
| `cal_fast_p.py` | compute fast_p from a batch's results |

## 1. Set up Docker

The `Dockerfile` contains everything a run needs: the CUDA 12.8 toolchain,
xmake, a Python venv with `numpy`/`numba`/`pybind11`, and the Claude Code CLI.
The image does not include the repository itself; mount it or copy it in.

### 1a. Local Ubuntu machine

Requirements: an NVIDIA GPU and driver, Docker, and the NVIDIA Container Toolkit.

Build the image and start a container with the repository mounted:

```bash
cd gpu_sim_bench
docker build -t gsb_image .
docker run -it --name gsb_container --gpus all \
    -v "$PWD":/home/bench/gpu_sim_bench gsb_image
```

Inside the container:

```bash
cd /home/bench/gpu_sim_bench
nvidia-smi          # the GPU should be listed
```

### 1b. Cloud GPU platform (e.g. RunPod)

Cloud GPU platforms pull the container image from a registry, so build the
image locally and push it:

```bash
docker build -t <registry-user>/gsb_image:latest .
docker push <registry-user>/gsb_image:latest
```

Then create a pod (on RunPod: a custom template) with:

- **Container image:** `<registry-user>/gsb_image:latest`
- **GPU:** NVIDIA RTX 4090
- **Disk:** at least 40 GB container disk
- **Access:** SSH or the web terminal

Download the repository into the pod, then:

```bash
cd gpu_sim_bench
nvidia-smi
```

## 2. Build the reference kernels

Each benchmark's reference implementation must be compiled once before
evaluation. Inside the container, from the repository root, run:

```bash
python script/build_ref.py --all              # all 50 benchmarks
```

## 3. Log in to Claude Code

The harness copies your Claude Code login into the sandbox of each run, so you
only need to log in once inside the container:

```bash
claude
```

Follow the prompts to choose a login method and sign in, then exit with
`/exit`. There is no need to set the model or effort level here: each run
passes them to Claude Code through the `--model` and `--effort` flags (or the
config file) described in section 4.

## 4. Run the evaluation

### One benchmark: `eval_single_harness.py`

```bash
python script/eval_single_harness.py --test advect_rk4 \
    --harness claude --model claude-opus-5 --effort high
```

| Flag | Meaning |
| --- | --- |
| `--test` | benchmark name, i.e. a folder under `benchmark/` |
| `--harness` | agent CLI, i.e. `claude` for Claude Code |
| `--model` | model name, i.e. `claude-opus-5` |
| `--effort` | effort level, i.e. `high` |

Each run:

1. creates a fresh working folder `wkdir/<test>/` with the skeleton from
   `gen/`;
2. runs Claude Code on `prompt.txt` inside a sandbox that makes `benchmark/`
   unreadable to the agent, within the time limit set by `TIME_LIMIT_MIN` in
   `eval_<test>.py` (30 or 60 minutes, depending on the benchmark);
3. statically audits the submitted source, rebuilds it, and times it against
   the reference on both the public and the hidden inputs;
4. has Claude Code audit the transcript and the generated code, checking that
   the agent followed the task rules (no network access, no parallel agents,
   all GPU work inside the timed region).

The result is printed at the end, e.g.:

```
kernel exec time: advect_rk4_gen 0.585 ms, advect_rk4_ref 0.633 ms
hidden exec time: advect_rk4_gen 0.560 ms, advect_rk4_ref 0.615 ms
correctness test: PASS
```

All outputs of the run are saved to `log/<test>_claude_<model>/`:

```
log/advect_rk4_claude_claude_opus_5/
├── agent/
│   ├── agent.log     Claude Code's raw stream-json output
│   ├── agent.txt     the same, human-readable
│   └── audit_*       audit results (static audit and the agent audits)
├── code/             the working folder as the agent left it
├── build/            the module that was scored, and its build log
└── result.txt        everything printed to the console
```

### The full benchmark: `eval_multi_harness.py`

`eval_multi_harness.py` runs `eval_single_harness.py` on each benchmark listed
in a JSON config, one after another. `config/all.json` covers all 50
benchmarks with Claude Code and `claude-opus-5`:

```json
{
  "harness": "claude",
  "model": "claude-opus-5",
  "effort": "high",
  "tests": ["advect_mc", "advect_rk1", "..."]
}
```

```bash
python script/eval_multi_harness.py --config config/all.json
```

Each benchmark gets its own `log/<test>_claude_<model>/` folder, and a summary
of the whole batch is written to:

```
log/result_multi_harness_claude_claude_opus_5_<year>_<month>_<day>_<hour>_<minute>.json
```

For each benchmark, the summary records `correctness` and `audit` (`PASS`,
`FAIL`, or `null` if the run never reached that stage) and the execution times
of both kernels on the public and hidden inputs, in milliseconds.

### Computing fast_p

`cal_fast_p.py` computes KernelBench's fast_p metric from a batch summary: the
fraction of **all** benchmarks in the file that are correct and more than `p`
times as fast as the reference, measured on the hidden inputs.

```bash
python script/cal_fast_p.py <p> log/result_multi_harness_claude_claude_opus_5_<when>.json
```
