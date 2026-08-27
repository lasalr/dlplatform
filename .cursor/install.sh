#!/usr/bin/env bash
#
# Idempotent Cloud Agent install for DLplatform.
# Runs from /workspace after the repository is checked out.
#
# Installs:
#   * RabbitMQ (the message broker every distributed experiment needs)
#   * the runtime Python dependencies
#   * the DLplatform package itself (editable install)
#
# NOTE on dependencies: piprequirements.txt pins the original research stack
# (TensorFlow 1.9 / Keras 2.1.4 / numpy 1.16 / torch 1.1). Those wheels do not
# exist for modern Python and cannot be installed on Ubuntu 24.04 / Python 3.12.
# The maintained, importable path uses numpy / scipy / scikit-learn / pika (the
# same minimal set declared on the feature_radon_machine branch's
# requirements.txt), which is what we install here.
set -euo pipefail

SUDO=""
if [ "$(id -u)" -ne 0 ]; then
    SUDO="sudo"
fi

echo "==> Installing RabbitMQ server"
export DEBIAN_FRONTEND=noninteractive
$SUDO apt-get update -qq
$SUDO apt-get install -y -qq rabbitmq-server

echo "==> Installing Python dependencies"
python3 -m pip install --break-system-packages -q --upgrade pip
python3 -m pip install --break-system-packages -q numpy scipy scikit-learn pika

echo "==> Installing DLplatform (editable)"
python3 -m pip install --break-system-packages -q -e .

echo "==> Verifying imports"
python3 - <<'PY'
import DLplatform
from DLplatform.coordinator import Coordinator
from DLplatform.communicating import RabbitMQComm
from DLplatform.learning.batch.sklearnClassifiers import LogisticRegression
from DLplatform.aggregating import Average, GeometricMedian
print("DLplatform and dependencies import successfully")
PY

echo "==> install.sh complete"
