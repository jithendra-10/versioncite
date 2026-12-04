---
title: Configure Liveness, Readiness and Startup Probes
content_type: task
---

This fixture task shows how to configure probes for a container.

## {{% heading "prerequisites" %}}

You need a cluster and the kubectl command-line tool.

## Define a liveness command

A liveness probe that runs a command restarts the container when the command exits non-zero.
Set `initialDelaySeconds` and `periodSeconds` to control timing.

## Define a TCP liveness probe

A TCP probe opens a socket to the container port; success means the port accepted the connection.

## Protect slow starting containers with startup probes

Use a startup probe with `failureThreshold` times `periodSeconds` long enough to cover the
worst-case startup time.
