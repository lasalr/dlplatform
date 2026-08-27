#!/usr/bin/env bash
#
# Per-boot startup for DLplatform: bring up the RabbitMQ broker.
# Idempotent - safe to run on every container start.
set -euo pipefail

SUDO=""
if [ "$(id -u)" -ne 0 ]; then
    SUDO="sudo"
fi

if $SUDO rabbitmqctl status >/dev/null 2>&1; then
    echo "rabbitmq-server already running"
    exit 0
fi

echo "==> Starting rabbitmq-server"
$SUDO service rabbitmq-server start || true

for _ in $(seq 1 30); do
    if $SUDO rabbitmqctl status >/dev/null 2>&1; then
        echo "rabbitmq-server is up"
        exit 0
    fi
    sleep 1
done

echo "rabbitmq-server did not become ready in time" >&2
exit 1
