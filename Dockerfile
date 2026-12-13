# Change 'base' to 'runtime' to get libcublas, libcusparse, etc.
FROM nvidia/cuda:13.0.0-runtime-ubuntu24.04

RUN apt-get update && apt-get install -y \
    python3 \
    python3-pip \
    python3-venv \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.txt .
RUN pip3 install --no-cache-dir --break-system-packages -r requirements.txt

# S1 dual-backend: standalone Strata venv (rebuilt in-image, NOT a symlink to
# the host miniconda3 — the host venv is fragile). server.py only needs the
# pinned Python packages; the C++ engine binary is mounted at runtime.
COPY strata-requirements.txt /tmp/strata-requirements.txt
RUN python3 -m venv /opt/strata-venv \
    && /opt/strata-venv/bin/pip install --no-cache-dir --upgrade pip \
    && /opt/strata-venv/bin/pip install --no-cache-dir -r /tmp/strata-requirements.txt \
    && rm -f /tmp/strata-requirements.txt

# P2 dual-backend: standalone Basalt venv (same pattern as Strata: rebuilt in
# image, NOT a symlink to the host .venv — the host one is python 3.11, the
# image is 3.12, ABI mismatch). `bin/basalt serve` execs `<python> -m
# serve.server`; the scheduler passes this interpreter as `--python` (config
# basalt.python), so PATH does not decide it. The C++ engine binary and the
# model pack are mounted at runtime (/opt/basalt, DataSSD/basalt-models).
COPY basalt-requirements.txt /tmp/basalt-requirements.txt
RUN python3 -m venv /opt/basalt-venv \
    && /opt/basalt-venv/bin/pip install --no-cache-dir --upgrade pip \
    && /opt/basalt-venv/bin/pip install --no-cache-dir -r /tmp/basalt-requirements.txt \
    && rm -f /tmp/basalt-requirements.txt

COPY . .

RUN ln -s /usr/bin/python3 /usr/bin/python

ENV PYTHONUNBUFFERED=1
EXPOSE 8083

ENTRYPOINT ["python", "scheduler.py"]
CMD []
