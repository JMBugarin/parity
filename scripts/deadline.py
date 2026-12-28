"""Check the times for deploy/eks/deadline.yaml and print them as its parameters.

usage: deadline.py ALARM NODES CLUSTER STOP, in UTC, for example 2026-12-28T06:00:00
"""
import sys
from datetime import datetime, timedelta, timezone


def parameters(now, *times):
    alarm, nodes, cluster, stop = (datetime.strptime(t, "%Y-%m-%dT%H:%M:%S") for t in times)
    if not now < alarm < nodes < cluster:
        raise ValueError("the order must be: now, alarm, nodes, cluster")
    if stop - cluster < timedelta(hours=1):
        raise ValueError("the deletions come every 15 minutes and need an hour after the cluster time")
    return " ".join(f"{name}={t}" for name, t in zip(("AlarmAt", "NodesAt", "ClusterAt", "StopAt"), times))


if __name__ == "__main__":
    print(parameters(datetime.now(timezone.utc).replace(tzinfo=None), *sys.argv[1:]))
