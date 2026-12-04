---
title: Pod Lifecycle
content_type: concept
weight: 30
---

<!-- overview -->

This fixture page describes how a {{< glossary_tooltip text="Pod" term_id="pod" >}}
moves through phases from creation to termination.

<!-- body -->

## Pod phase

A Pod reports one of these phases: `Pending`, `Running`, `Succeeded`, `Failed` or `Unknown`.

{{< note >}}
The phase is a summary, not a full state machine.
{{< /note >}}

### Container restart policy

The `restartPolicy` field accepts `Always`, `OnFailure` and `Never`. The default is `Always`.

## Pod readiness gates

{{< feature-state for_k8s_version="v1.14" state="stable" >}}

Readiness gates let you inject extra conditions into Pod readiness.

```yaml
# A heading-like line inside a code block must not split the chunk
## not a heading
spec:
  readinessGates:
    - conditionType: "example.com/feature-1"
```

## {{% heading "whatsnext" %}}

Read about container probes.
