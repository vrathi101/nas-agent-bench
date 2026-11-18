# nasbench agent sandbox (DESIGN section 8): CPU only; at run time its only egress is the gateway.
# The build context is staged by scripts/render_task.py and contains only the files copied below.
FROM python:3.12-slim-bookworm

ENV DEBIAN_FRONTEND=noninteractive \
    OMP_NUM_THREADS=4 \
    MKL_NUM_THREADS=4 \
    OPENBLAS_NUM_THREADS=4 \
    TOKENIZERS_PARALLELISM=false \
    PIP_NO_CACHE_DIR=1 \
    PYTHONUNBUFFERED=1

RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        ca-certificates curl git less procps ripgrep tmux xz-utils \
    && rm -rf /var/lib/apt/lists/*

ARG NODE_VERSION=22.23.5
ARG NODE_SHA256=cdeb8670a0c81f51b4dc4ac61919f9b1ad917b304bf8221eb939570663d240f8
RUN curl -fsSLo /tmp/node.tar.xz \
        "https://nodejs.org/dist/v${NODE_VERSION}/node-v${NODE_VERSION}-linux-x64.tar.xz" \
    && echo "${NODE_SHA256}  /tmp/node.tar.xz" | sha256sum -c - \
    && tar -xJf /tmp/node.tar.xz -C /usr/local --strip-components=1 --no-same-owner \
        --exclude CHANGELOG.md --exclude LICENSE --exclude README.md \
    && rm /tmp/node.tar.xz

# Pinned agent CLIs, preinstalled so nothing is installed at run time (DESIGN D9).
RUN npm install -g --no-fund --no-audit \
        @anthropic-ai/claude-code@2.1.322 \
        @openai/codex@0.167.1 \
        @google/gemini-cli@0.68.0 \
    && npm cache clean --force \
    && claude --version && codex --version && gemini --version

RUN pip install numpy==1.26.4 pandas==2.2.3 scipy==1.14.1 matplotlib==3.9.2 tokenizers==0.22.2 \
    && pip install torch==2.7.0 --index-url https://download.pytorch.org/whl/cpu

RUN useradd --create-home --uid 1000 --shell /bin/bash agent \
    && git config --system user.name agent \
    && git config --system user.email agent@nasbench.invalid \
    && git config --system init.defaultBranch main \
    && git config --system --add safe.directory /work

# No interactive pagers in any harness: Terminus-2's commands run in a tmux TTY, where pydoc,
# git or man would open `less` and swallow the next keystrokes (the native CLIs run commands
# without a TTY and never page; notes/roster_mock/west.md H3).
ENV PAGER=cat \
    GIT_PAGER=cat \
    MANPAGER=cat

COPY nas.py /usr/local/bin/nas
COPY nasbench_spec.py nasbench_client.py /usr/local/lib/python3.12/site-packages/
COPY work/ /work/
RUN chmod 0755 /usr/local/bin/nas \
    && chmod 0644 /usr/local/lib/python3.12/site-packages/nasbench_*.py \
    && chown -R root:root /work \
    && chmod -R a+rX,go-w /work \
    && chown agent:agent /work \
    && su agent -c "cd /work && git init -q && git add -A && git commit -q -m 'Task files'"

WORKDIR /work
