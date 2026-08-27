# Distributed Learning Platform (DLplatform)

**DLplatform** is a Python framework for running large-scale experiments with distributed / federated learners. A central **Coordinator** orchestrates multiple **Workers**; each worker trains a local model on its own data stream and exchanges model parameters through a message broker (RabbitMQ). Synchronization and aggregation strategies are pluggable, so you can compare periodic averaging, dynamic (delta-based) protocols, geometric-median aggregation, and related setups under one API.

| | |
|---|---|
| **Package** | `DLplatform` |
| **Version** | 0.0.6 (`setup.py`) |
| **License** | Apache 2.0 |
| **Python** | > 3.5 (historically developed with Python 3.5–3.7) |
| **Authors** | Michael Kamp, Linara Adilova (Fraunhofer IAIS) |

---

## Table of contents

1. [Architecture overview](#architecture-overview)
2. [Repository layout](#repository-layout)
3. [Core runtime](#core-runtime)
4. [Communication](#communication)
5. [Synchronization](#synchronization)
6. [Aggregation](#aggregation)
7. [Learning backends](#learning-backends)
8. [Parameters](#parameters)
9. [Data provisioning](#data-provisioning)
10. [Stopping criteria](#stopping-criteria)
11. [Experiment logging](#experiment-logging)
12. [Installation](#installation)
13. [Docker](#docker)
14. [API documentation (Sphinx)](#api-documentation-sphinx)
15. [Extending the framework](#extending-the-framework)
16. [Message protocol summary](#message-protocol-summary)
17. [Copyright and contributors](#copyright-and-contributors)

---

## Architecture overview

A distributed experiment consists of:

- **One Coordinator** — registers workers, runs the chosen synchronization protocol, aggregates models, redistributes updates, and can shut down the system when too few workers remain.
- **Many Workers** — each owns a learner, a data scheduler (separate process), and a communicator (separate process). Workers train locally and report *violations* (or finish training) so the coordinator can balance / average parameters.
- **RabbitMQ** — topic exchanges connect workers and the coordinator. Experiment isolation uses a `uniqueId` suffix on exchange names so multiple runs can share one broker.

```
┌─────────────┐     RabbitMQ      ┌──────────────────┐
│  Worker 0   │◄─────────────────►│                  │
│  Worker 1   │◄─────────────────►│   Coordinator    │
│  Worker N   │◄─────────────────►│  + Synchronizer  │
└─────────────┘                   │  + Aggregator    │
      │                           └──────────────────┘
      │ Pipe / Queue (local IPC)
      ▼
 DataScheduler  Communicator
```

Each worker process wires three roles:

| Component | Role |
|-----------|------|
| `Learner` | Trains on examples; checks sync conditions; sends/receives models |
| `DataScheduler` | Streams labeled examples `(x, y)` into the worker via a pipe |
| `Communicator` | Publishes/consumes RabbitMQ messages; forwards them on a multiprocessing queue |

The coordinator runs a loop that consumes messages (`registration`, `deregistration`, `violation`, `balancing`) and calls `Synchronizer.evaluate(...)` to decide whether to request more models or send an aggregated update.

---

## Repository layout

```
dlplatform/
├── DLplatform/                 # Installable Python package
│   ├── coordinator.py          # Coordinator + initialization handlers
│   ├── worker.py               # Worker runtime
│   ├── baseClass.py            # Shared naming + logging base
│   ├── learningLogger.py       # Experiment artifact logging
│   ├── exceptions.py
│   ├── aggregating/            # Model aggregation strategies
│   ├── communicating/          # Abstract Communicator + RabbitMQ
│   ├── dataprovisioning/       # DataSource / DataScheduler
│   ├── learning/               # Learners, factories, Keras / PyTorch / sklearn
│   ├── parameters/             # Library-specific parameter wrappers
│   ├── synchronizing/          # Sync protocols (periodic, dynamic, …)
│   └── stopping/               # Stopping criteria
├── public/                     # Sphinx docs (GitLab Pages)
├── setup.py                    # Package metadata (v0.0.6)
├── piprequirements.txt         # Pinned runtime dependencies
├── Dockerfile                  # Ubuntu + RabbitMQ + package install
├── .gitlab-ci.yml              # Sphinx build / Pages deploy
├── LICENSE                     # Apache 2.0
└── readme.md
```

Companion application code (e.g. dataset-specific `DataSource` implementations and experiment drivers) is expected outside this repo. The included `Dockerfile` copies sibling directories `dlapplication` and `dlplatform` into the image for a full experiment environment.

---

## Core runtime

### `Coordinator` (`DLplatform/coordinator.py`)

Central control process.

**Responsibilities**

- Accept worker **registration** / **deregistration**
- Apply an **initialization handler** when workers join
- On **violation** or **balancing** replies, invoke the configured `Synchronizer`
- Send aggregated models (`sendAggregatedModel`) or balancing requests (`sendBalancingRequest`)
- Optionally wait for `minStartNodes` before distributing start parameters
- Optionally force remaining workers to exit when active count falls below `minStopNodes`
- Exit when no active workers remain

**Initialization handlers**

| Class | Behavior |
|-------|----------|
| `InitializationHandler` | Leave each worker’s submitted parameters unchanged |
| `UseFirstInitHandler` | Reuse the first registered worker’s parameters for all later joiners |
| `NoisyInitHandler` | Same as first-init, then add noise (implementation incomplete / TODO) |

**Typical setup**

```python
from DLplatform.coordinator import Coordinator, UseFirstInitHandler
from DLplatform.communicating import RabbitMQComm
from DLplatform.synchronizing import PeriodicSync
from DLplatform.aggregating import Average

coord = Coordinator(minStartNodes=4, minStopNodes=1)
coord.setCommunicator(RabbitMQComm(...))
sync = PeriodicSync()
sync.setAggregator(Average())
coord.setSynchronizer(sync)
coord.setInitHandler(UseFirstInitHandler())
coord.setLearningLogger(logger)
coord.run()
```

### `Worker` (`DLplatform/worker.py`)

Per-node runtime. Requires an identifier (string), a `Learner`, a `Communicator`, and a `DataScheduler`.

**Loop**

1. Start data scheduler and communicator processes
2. Register with the coordinator (request initial model)
3. Drain the data buffer into the learner when `learner.canObtainData()` is true
4. Handle incoming messages: new models, balancing requests, exit
5. Shut down when the learner is no longer alive

```python
from DLplatform.worker import Worker

w = Worker("0")
w.setLearner(learner)
w.setCommunicator(comm)
w.setDataScheduler(scheduler)
w.run()
```

### `baseClass`

Most components inherit from `baseClass`, which provides a name and a Python `logging` logger (stream handler). Loggers are pickle-safe for multiprocessing by storing only the logger name across process boundaries.

---

## Communication

### Abstract API — `Communicator`

Runs as a `multiprocessing.Process`. Incoming broker messages are pushed onto a consumer queue consumed by the worker or coordinator.

Key publish methods (implemented by concrete backends):

| Method | Purpose |
|--------|---------|
| `sendRegistration` | Worker joins and submits current parameters |
| `sendDeregistration` | Worker finished / stopping |
| `sendViolation` | Local sync condition failed; trigger balancing |
| `sendParameters` | Reply to a balancing request |
| `sendBalancingRequest` | Coordinator asks a worker for its model |
| `sendAggregatedModel` | Coordinator pushes averaged (or otherwise combined) parameters |
| `sendExitRequest` | Coordinator asks a worker to stop |

### RabbitMQ — `RabbitMQComm`

Concrete communicator using [pika](https://pika.readthedocs.io/).

- Separate publish and consume connections (broker best practice)
- Topic exchanges: `coordinator{uniqueId}` and `nodes{uniqueId}`
- `uniqueId` (typically the experiment PID) isolates concurrent experiments on one broker
- Durable-style configuration favors reliability (acks / exclusive consume queues)
- Pickle-safe reconnect of publish connections under Windows multiprocessing

Constructor arguments: `hostname`, `port`, `user`, `password`, `uniqueId`.

---

## Synchronization

All protocols subclass `Synchronizer` and expose:

- `evaluateLocal(param, paramRef)` — checked on the **learner** (periodic vs. divergence thresholds)
- `evaluate(nodesDict, activeNodes)` — checked on the **coordinator** during balancing; returns `(node_ids, aggregated_params_or_None, flags)`

Set an aggregator with `setAggregator(...)`.

| Class | Module | Behavior |
|-------|--------|----------|
| `PeriodicSync` | `synchronizing/periodic.py` | Sync whenever local period elapses; averages when all active nodes’ params are present |
| `DynamicSync` | `synchronizing/dynamic.py` | On any violation, pull **all** active workers and average; sets `{"setReference": True}` |
| `DynamicHedgeSync` | `synchronizing/dynamic.py` | Local balancing with exponentially growing request sets; falls back to full sync if ≥ half of nodes are involved |
| `AggregationAtTheEnd` | `synchronizing/aggAtTheEnd.py` | Aggregate once all nodes have reported (batch / one-shot style) |
| `NoSync` | `synchronizing/nosync.py` | Echo a single node’s model back (`{"nosync": True}`); no multi-node averaging |

**Dynamic protocols** use a divergence threshold `delta` and `Aggregator.calculateDivergence` against a reference model.

**Flags** commonly returned to workers:

- `setReference: True` — update the learner’s reference model (full sync)
- `nosync: True` — no-sync path

---

## Aggregation

Aggregators combine a list of `Parameters` into one model.

| Class | Method | Divergence |
|-------|--------|------------|
| `Average` | Component-wise arithmetic mean | Squared Euclidean distance |
| `GeometricMedian` | Geometric median (Weiszfeld-style iteration on vectorized params) | Euclidean distance |

Both support `Parameters` objects that implement `add`, `scalarMultiply`, `getCopy`, and (for geometric median) `toVector` / `fromVector`.

---

## Learning backends

### Hierarchy

```
Learner (abstract)
├── IncrementalLearner   # online / mini-batch updates + periodic local checks
└── BatchLearner         # train once on collected data, then report & stop
```

**IncrementalLearner** — accumulates examples until `batchSize`, calls `update`, logs loss/predictions, checks the local sync condition every `syncPeriod` batches, and may stop via a stopping criterion.

**BatchLearner** — collects data until the stopping criterion fires, trains once (`train`), reports a violation so the coordinator can aggregate, then stops after receiving the aggregated model.

### Built-in implementations

| Learner | Type | Backend | Factory |
|---------|------|---------|---------|
| `KerasNN` | Incremental | Keras + TensorFlow session | `KerasLearnerFactory` |
| `PyTorchNN` | Incremental | PyTorch `nn.Module` | `PytorchLearnerFactory` |
| `LogisticRegression` | Batch | scikit-learn | `SklearnBatchLearnerFactory` |

Factories construct fresh learner instances per worker (important for process isolation and GPU sessions).

Example (Keras):

```python
from DLplatform.learning.factories.kerasLearnerFactory import KerasLearnerFactory, KerasNetwork

class MyNet(KerasNetwork):
    def __call__(self):
        # return a compiled-ready Keras model architecture
        ...

factory = KerasLearnerFactory(
    network=MyNet(),
    updateRule="Adam",
    learningRate=0.001,
    lossFunction="categorical_crossentropy",
    batchSize=32,
    syncPeriod=10,
)
learner = factory.getLearner()
learner.setSynchronizer(sync)          # same protocol object / config as coordinator side expects locally
learner.setStoppingCriterion(criterion)
learner.setLearningLogger(logger)
```

---

## Parameters

`Parameters` is an abstract value object for model weights with algebra used by aggregators:

- `get` / `set`
- `add`, `scalarMultiply`
- `distance`, `getCopy`
- `toVector` / `fromVector`

Concrete types:

| Class | File | Used by |
|-------|------|---------|
| `KerasNNParameters` | `parameters/kerasNNParameters.py` | Keras learners |
| `PyTorchNNParameters` | `parameters/pyTorchNNParameters.py` | PyTorch learners |
| `VectorParameter` | `parameters/vectorParameters.py` | sklearn / vector models |

---

## Data provisioning

```
DataSource (abstract)          # prepare() + getNext() -> (x, y)
    ▲
DataScheduler (Process)        # endless generateSamples loop
├── BatchDataScheduler         # push as fast as source allows
└── IntervalDataScheduler      # sleep `_interval` seconds between samples
```

- Implement dataset-specific sources by subclassing `DataSource` (`prepare` opens files/handles in the scheduler process; `getNext` yields the next example).
- `DataSourceFactory.getDataSource(nodeId)` is the hook for per-worker partitions / non-IID splits.
- Schedulers send pickled examples over a simplex pipe to the worker.

---

## Stopping criteria

| Class | Stops when |
|-------|------------|
| `MaxAmountExamples` | `seenExamples >= maxAmount` |
| `Timeout` | Elapsed time since `startTimestamp` ≥ `duration` |

Used by learners during training; when met, the learner deregisters and the worker shuts down its subprocesses.

---

## Experiment logging

`LearningLogger` writes timestamped artifacts under `{path}/{id}/` (e.g. `coordinator`, `worker0`):

| File | Content |
|------|---------|
| `losses.txt` | Training loss |
| `predictions.txt` | Predictions vs. labels |
| `violations.txt` | Local condition checks / violations |
| `balancing.txt` | Coordinator balancing events |
| `registrations.txt` | Registration traffic |
| `balancing_requests.txt` | Balancing request messages |
| `send_model.txt` | Model send/receive sizes |
| Model pickles | Init / start / averaged / final states (when logged) |

Log level `DEBUG` records all local checks; `NORMAL` focuses on actual violations and balancing outcomes. Communicators also attach a learning logger to measure communication volume.

---

## Installation

### From source

```bash
cd dlplatform
python setup.py install
# or
pip install -e .
```

### Dependencies

Install from `piprequirements.txt` (versions reflect the original research stack):

```bash
pip install -r piprequirements.txt
```

Notable dependencies:

- **Messaging:** `pika` (RabbitMQ client)
- **ML:** `keras`, `tensorflow-gpu` / TensorFlow, `torch`, `scikit-learn`, `numpy`, `scipy`
- **Other:** `Pillow`, `joblib`, `protobuf`, …

**Historical environment notes** (from earlier project docs): Python 3.5.2+, Anaconda, and for GPU users CUDA 8.0 + cuDNN 5.1 were used with TensorFlow 1.x / PyTorch 1.1. Modern stacks may need dependency updates; the APIs above are the stable surface of this package.

### RabbitMQ

A running RabbitMQ server is required. Default client settings typically use `localhost:5672` with broker credentials you pass into `RabbitMQComm`.

---

## Docker

`Dockerfile` builds an Ubuntu 18.04 image that:

1. Installs and enables **RabbitMQ**
2. Installs Python 3 and packages from `piprequirements.txt`
3. Expects sibling dirs `dlapplication` and `dlplatform` (copied as `dlapplication-dev` / `dlplatform-dev`)
4. Runs `python3 setup.py install` for the platform
5. Starts RabbitMQ and drops into bash

```bash
# from a parent directory that contains both repos
docker build -f dlplatform/Dockerfile -t dlplatform .
docker run -it dlplatform
```

---

## API documentation (Sphinx)

Sphinx sources live under `public/`:

- `public/conf.py` — project *Distributed Learning Platform*, autodoc + RTD theme hooks
- `public/index.rst` — docs entry point

GitLab CI (`.gitlab-ci.yml`) builds HTML with `sphinx-build -b html . public` and deploys Pages from `master`.

```bash
cd public
pip install sphinx sphinx_rtd_theme sphinxcontrib-bibtex
sphinx-build -b html . _build/html
```

---

## Extending the framework

| Extension point | How |
|-----------------|-----|
| New sync protocol | Subclass `Synchronizer`; implement `evaluate` / `evaluateLocal` |
| New aggregator | Subclass `Aggregator`; implement `__call__` and optionally `calculateDivergence` |
| New learner | Subclass `IncrementalLearner` or `BatchLearner`; implement train/update and parameter get/set |
| New ML library | Add a `Parameters` subclass + learner + factory |
| New dataset | Subclass `DataSource` (+ optional `DataSourceFactory`) |
| New transport | Subclass `Communicator` (RabbitMQ is the only built-in backend) |
| New stop rule | Subclass `StoppingCriterion` |

Keep coordinator and workers on the **same** logical sync/aggregator configuration so local violation checks match global balancing behavior.

---

## Message protocol summary

**Worker → Coordinator** (exchange `coordinator{uniqueId}`)

| Routing key | Payload idea |
|-------------|--------------|
| `registration` | `{id, param}` |
| `deregistration` | `{id, param}` |
| `violation` | `{id, param}` |
| `balancing` | `{id, param}` (reply to request) |

**Coordinator → Worker** (exchange `nodes{uniqueId}`, topics include worker id)

| Topic pattern | Meaning |
|---------------|---------|
| `…newModel…` | Aggregated / initial parameters + flags |
| `…request…` | Please send current parameters |
| `…exit…` | Stop training and shut down |

Bodies are typically `pickle`-serialized dicts. Message sizes are logged for communication analysis.

---

## Copyright and contributors

Copyright © 2020–2021 Fraunhofer IAIS and the Distributed Learning Platform contributors.  
Licensed under the **Apache License 2.0** — see [`LICENSE`](LICENSE).

**Core contributors**

- Michael Kamp — info@michaelkamp.org  
- Linara Adilova — linara.adilova@iais.fraunhofer.de  

**Further contributors**

- Tim Wirtz — tim.tirtz@iais.fraunhofer.de  
- Joachim Sicking — joachim.sicking@iais.fraunhofer.de  
- Nathalie Paul — nathalie.paul@iais.fraunhofer.de  
- Alexander Zimmermann — alexander.zimmermann@iais.fraunhofer.de  
