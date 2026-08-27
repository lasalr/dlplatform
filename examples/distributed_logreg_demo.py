"""End-to-end DLplatform demo: distributed logistic regression over RabbitMQ.

This script exercises the real DLplatform runtime end to end against a live
RabbitMQ broker:

* a real ``Coordinator`` process (with ``AggregationAtTheEnd`` synchronization,
  ``Average`` aggregation and ``UseFirstInitHandler`` initialization) consuming
  from the ``coordinator`` topic exchange;
* several worker processes, each training a real ``LogisticRegression``
  ``BatchLearner`` on its own data shard and exchanging ``VectorParameter``
  models with the coordinator through the platform's ``RabbitMQComm``.

The message flow that is driven is exactly the one the platform uses:

    worker --registration--> coordinator --newModel(initial)--> worker
    worker --violation-----> coordinator --newModel(aggregated)--> worker
    worker --deregistration-> coordinator (exits when no active workers remain)

At the end the script checks that the aggregated model every worker received
equals the component-wise mean of the workers' locally trained models, which is
what ``Average`` is expected to produce. It exits non-zero if anything fails so
it can be used as an environment smoke test.
"""

import argparse
import os
import pickle
import shutil
import sys
import time
import multiprocessing as mp

import numpy as np
import pika

from DLplatform.coordinator import Coordinator, UseFirstInitHandler
from DLplatform.communicating import RabbitMQComm
from DLplatform.synchronizing.aggAtTheEnd import AggregationAtTheEnd
from DLplatform.aggregating import Average
from DLplatform.learning.batch.sklearnClassifiers import LogisticRegression
from DLplatform.learningLogger import LearningLogger

HOST = os.environ.get("RABBITMQ_HOST", "localhost")
PORT = int(os.environ.get("RABBITMQ_PORT", "5672"))
USER = os.environ.get("RABBITMQ_USER", "guest")
PW = os.environ.get("RABBITMQ_PASSWORD", "guest")


def make_shards(n_nodes, n_per_node, n_features, seed=0):
    """Create IID binary-classification shards, one per worker."""
    rng = np.random.RandomState(seed)
    w_true = rng.randn(n_features)
    b_true = 0.3
    shards = []
    for _ in range(n_nodes):
        X = rng.randn(n_per_node, n_features)
        y = (X.dot(w_true) + b_true > 0).astype(int)
        # Guarantee both classes are present so LogisticRegression can fit.
        if len(np.unique(y)) < 2:
            y[0], y[1] = 0, 1
        shards.append((X, y))
    return shards


def run_coordinator(unique_id, n_nodes, logdir):
    comm = RabbitMQComm(HOST, PORT, USER, PW, unique_id)
    logger = LearningLogger(path=logdir, id="coordinator")
    comm.setLearningLogger(logger)

    coord = Coordinator(minStartNodes=n_nodes, minStopNodes=0)
    coord.setCommunicator(comm)
    sync = AggregationAtTheEnd()
    sync.setAggregator(Average())
    coord.setSynchronizer(sync)
    coord.setInitHandler(UseFirstInitHandler())
    coord.setLearningLogger(logger)

    print("[coordinator] starting, waiting for %d workers" % n_nodes, flush=True)
    try:
        coord.run()
    except SystemExit:
        print("[coordinator] all workers deregistered - shutting down", flush=True)


def run_worker(unique_id, node_id, shard, n_features, result_path, logdir):
    X, y = shard
    dim = n_features + 1  # coefficients + intercept

    # Consume side: a dedicated connection bound to this worker's topics,
    # mirroring how RabbitMQComm sets up worker consumption.
    creds = pika.PlainCredentials(USER, PW)
    conn = pika.BlockingConnection(
        pika.ConnectionParameters(host=HOST, port=PORT, credentials=creds, heartbeat=0)
    )
    ch = conn.channel()
    ex_nodes = "nodes" + unique_id
    ex_coord = "coordinator" + unique_id
    ch.exchange_declare(exchange=ex_nodes, exchange_type="topic")
    ch.exchange_declare(exchange=ex_coord, exchange_type="topic")
    queue = ch.queue_declare(queue="", exclusive=True).method.queue
    for rk in ["#." + node_id + ".#", "#." + node_id]:
        ch.queue_bind(exchange=ex_nodes, queue=queue, routing_key=rk)

    # Publish side: the real platform communicator.
    comm = RabbitMQComm(HOST, PORT, USER, PW, unique_id)
    comm.setLearningLogger(LearningLogger(path=logdir, id="worker" + node_id))

    learner = LogisticRegression(regParam=1.0, dim=dim)
    learner.setIdentifier(node_id)

    def wait_for_new_model(timeout=90):
        deadline = time.time() + timeout
        while time.time() < deadline:
            method, _props, body = ch.basic_get(queue=queue, auto_ack=True)
            if body:  # newModel messages carry a pickled dict; skip empty ones
                return pickle.loads(body)
            time.sleep(0.1)
        raise TimeoutError("worker %s timed out waiting for a model" % node_id)

    # 1) Register with freshly initialized parameters.
    comm.sendRegistration(node_id, learner.getParameters())
    print("[worker %s] registered" % node_id, flush=True)

    # 2) Receive the initial model distributed by the coordinator.
    init_msg = wait_for_new_model()
    learner.setModel(init_msg["param"], init_msg["flags"])
    print("[worker %s] received initial model" % node_id, flush=True)

    # 3) Train locally on this worker's shard.
    data = [(X[i], int(y[i])) for i in range(len(y))]
    score, _preds = learner.train(data)
    trained = learner.getParameters()
    print(
        "[worker %s] trained locally, acc=%.3f, model=%s"
        % (node_id, score, np.round(trained.get(), 4)),
        flush=True,
    )

    # 4) Report a violation carrying the trained model (BatchLearner behavior).
    comm.sendViolation(node_id, trained)

    # 5) Receive the aggregated model.
    agg_msg = wait_for_new_model()
    aggregated = agg_msg["param"]
    print(
        "[worker %s] received aggregated model=%s"
        % (node_id, np.round(aggregated.get(), 4)),
        flush=True,
    )

    np.save(result_path + "_trained.npy", trained.get())
    np.save(result_path + "_agg.npy", aggregated.get())

    # 6) Deregister so the coordinator can shut down.
    comm.sendDeregistration(node_id, aggregated)
    time.sleep(0.5)
    conn.close()
    print("[worker %s] done" % node_id, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--nodes", type=int, default=3)
    parser.add_argument("--samples-per-node", type=int, default=200)
    parser.add_argument("--features", type=int, default=4)
    parser.add_argument("--logdir", default="/tmp/dlplatform_demo_logs")
    args = parser.parse_args()

    if os.path.isdir(args.logdir):
        shutil.rmtree(args.logdir)
    os.makedirs(args.logdir, exist_ok=True)

    unique_id = "demo%d" % os.getpid()
    shards = make_shards(args.nodes, args.samples_per_node, args.features, seed=42)

    coord_proc = mp.Process(
        target=run_coordinator, args=(unique_id, args.nodes, args.logdir)
    )
    coord_proc.start()
    # Give the coordinator's consumer time to bind before workers register.
    time.sleep(5)

    workers = []
    result_paths = []
    for k in range(args.nodes):
        node_id = str(k)
        result_path = os.path.join(args.logdir, "worker" + node_id)
        result_paths.append(result_path)
        p = mp.Process(
            target=run_worker,
            args=(unique_id, node_id, shards[k], args.features, result_path, args.logdir),
        )
        p.start()
        workers.append(p)

    for p in workers:
        p.join(timeout=120)
    coord_proc.join(timeout=30)
    if coord_proc.is_alive():
        coord_proc.terminate()
        coord_proc.join()

    # Verify the aggregation result.
    trained = [np.load(rp + "_trained.npy") for rp in result_paths]
    aggregated = [np.load(rp + "_agg.npy") for rp in result_paths]
    expected_mean = np.mean(trained, axis=0)

    print("\n===== RESULT =====")
    for k, t in enumerate(trained):
        print("worker %d trained model : %s" % (k, np.round(t, 4)))
    print("expected component mean : %s" % np.round(expected_mean, 4))

    ok = True
    for k, agg in enumerate(aggregated):
        same = np.allclose(agg, expected_mean, atol=1e-6)
        print(
            "worker %d received agg  : %s  matches mean: %s"
            % (k, np.round(agg, 4), same)
        )
        ok = ok and same
    all_equal = all(np.allclose(aggregated[0], a, atol=1e-9) for a in aggregated)
    print("all workers agree on aggregated model: %s" % all_equal)

    if ok and all_equal:
        print("\nSUCCESS: distributed averaging over RabbitMQ produced the mean model.")
        return 0
    print("\nFAILURE: aggregated model did not match the expected mean.")
    return 1


if __name__ == "__main__":
    sys.exit(main())
