# syntax=docker/dockerfile:1
#
# gpu_sim_bench: CUDA toolchain, python env, agent CLIs, agent sandbox.
#
# The image carries what a run needs and not the repo itself -- clone that
# inside, or mount it, so the code you benchmark is the code you are editing
# rather than whatever was in the build context:
#
#   docker build -t gsb_image .
#   docker run -it --name gsb_container --gpus all gsb_image
#   git clone <your remote> gpu_sim_bench && cd gpu_sim_bench
#     # or: docker run ... -v "$PWD":/home/bench/gpu_sim_bench gsb_image
#
# No --security-opt flags needed: script/sandbox.sh confines the agent with a
# throwaway unix user and file permissions rather than namespaces, so it asks
# for no privilege a container platform withholds. It does need root, which is
# why the image ends as root.
# --name, not --rm: agent logins live in the container's writable layer.
#
# Then log in to whichever harness you are running -- `claude`, `codex login`,
# `opencode auth login`, `gemini`, `qwen` (or GEMINI_API_KEY / DEEPSEEK_API_KEY
# in the repo's .env, which is how gemini and dsh can be keyed instead) -- and:
#   cd benchmark/lbm_d3q27/ref && xmake -y && cd -
#   python script/eval_single_harness.py --test lbm_d3q27 --harness claude

FROM nvidia/cuda:12.8.1-devel-ubuntu22.04

SHELL ["/bin/bash", "-o", "pipefail", "-c"]
ENV DEBIAN_FRONTEND=noninteractive \
    LANG=C.UTF-8 \
    LC_ALL=C.UTF-8

# util-linux carries setpriv, which the sandbox uses to drop to the agent's
# throwaway user. The rest: build tooling and what the CLIs shell out to.
RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential \
        util-linux \
        ca-certificates \
        curl \
        git \
        gnupg \
        jq \
        less \
        libreadline-dev \
        procps \
        ripgrep \
        tmux \
        unzip \
        vim \
        xz-utils \
    && rm -rf /var/lib/apt/lists/*

# Distro python (3.10 on 22.04) in a venv: the xmake.lua probes shell out to
# `python`, a name only a venv provides, and it keeps pip off the system python.
# sandbox.sh binds it in via $CONDA_PREFIX, else `python`'s sys.prefix.
ENV VIRTUAL_ENV=/opt/venv
RUN apt-get update && apt-get install -y --no-install-recommends \
        python3 \
        python3-dev \
        python3-venv \
    && rm -rf /var/lib/apt/lists/* \
    && python3 -m venv "${VIRTUAL_ENV}" \
    && "${VIRTUAL_ENV}/bin/pip" install --no-cache-dir --upgrade pip \
    && "${VIRTUAL_ENV}/bin/pip" install --no-cache-dir \
        numpy==2.2.6 \
        numba==0.66.0 \
        llvmlite==0.48.0 \
        pybind11==3.0.4 \
        tbb==2023.1.0 \
    && chmod -R a+rX "${VIRTUAL_ENV}"

# Non-root: xmake refuses to run as root, and the CLIs want a real $HOME.
ARG USERNAME=bench
RUN useradd -m -s /bin/bash "${USERNAME}"

USER ${USERNAME}
ENV HOME=/home/${USERNAME}
WORKDIR ${HOME}

# xmake -> ~/.local/bin, lua runtime -> ~/.local/share/xmake; sandbox.sh binds both.
ARG XMAKE_VERSION=v2.9.7
ENV XMAKE_PROGRAM_DIR=${HOME}/.local/share/xmake
RUN curl -fsSL https://xmake.io/shget.text | bash -s "${XMAKE_VERSION}"

# Agent CLIs, unpinned: they are the subject under test, and self-update anyway.
# Each install path is where sandbox.sh looks for it.
RUN curl -fsSL https://claude.ai/install.sh | bash

# Four of the six harnesses are node scripts rather than binaries, and the
# distro's own node is far too old to run any of them. 24, not 22: dsh's
# releases require node >= 24.9, and on an older node npm finds no version of
# it to install (ETARGET).
USER root
ARG NODE_MAJOR=24
RUN curl -fsSL "https://deb.nodesource.com/setup_${NODE_MAJOR}.x" | bash - \
    && apt-get install -y --no-install-recommends nodejs \
    && rm -rf /var/lib/apt/lists/*
USER ${USERNAME}

# npm prefix under $HOME: launchers in ~/.local/bin, ~/.local/lib/node_modules
# beside them -- the pair sandbox.sh binds. Four of the harnesses ship this way,
# and each is a node script rather than a binary, which is why node above is
# installed for the container rather than left to the distro's own.
# --allow-scripts: npm 11 (node 24) skips dependencies' install scripts unless
# they are named, and node-pty's prebuild and dsh's spawn helper are among them.
RUN npm config set prefix "${HOME}/.local" \
    && npm install -g \
        --allow-scripts=@github/keytar,node-pty,@qwen-code/audio-capture,@deepseek-ai/dsh-subprocess-local,koffi,@google/genai,protobufjs \
        @openai/codex \
        @google/gemini-cli \
        @qwen-code/qwen-code \
        @deepseek-ai/dsh \
    && npm cache clean --force

# opencode: standalone binary in ~/.opencode/bin.
RUN curl -fsSL https://opencode.ai/install | bash

# No COPY of the repo: clone or mount it at run time. $HOME is where a clone
# lands, and what the CLIs treat as their home either way.
WORKDIR ${HOME}

# The venv must precede the system python: xmake.lua probes plain `python`.
# XMAKE_ROOT: only consulted when uid 0, and some hosts run the container as
# root; without it xmake aborts rather than building the reference.
ENV PATH=${HOME}/.local/bin:${HOME}/.opencode/bin:${VIRTUAL_ENV}/bin:/usr/local/cuda/bin:${PATH} \
    CLAUDE_CODE_DISABLE_AUTO_MEMORY=1 \
    XMAKE_ROOT=y

# Root, because script/sandbox.sh creates a throwaway user per run and drops to
# it. HOME stays /home/bench, so the CLIs and the credentials you log in with
# resolve the same either way. --build-arg FINAL_USER=bench for a shell that
# cannot run the benchmark but also cannot break anything.
ARG FINAL_USER=root
USER ${FINAL_USER}

CMD ["bash"]
