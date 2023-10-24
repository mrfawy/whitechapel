#!/usr/bin/env python

from Game import Game
import requests
from collections import Counter
import socket
import time

import ray

ray.init(address="auto", runtime_env={"conda": "../environment.yml"})

print(
    """This cluster consists of
    {} nodes in total
    {} CPU resources in total
""".format(
        len(ray.nodes()), ray.cluster_resources()["CPU"]
    )
)


@ray.remote
def f():
    g=Game()
    time.sleep(0.001)
    # Return IP address.
    return socket.gethostbyname(socket.gethostname())


object_ids = [f.remote() for _ in range(100000)]
ip_addresses = ray.get(object_ids)

print("Tasks executed")
for ip_address, num_tasks in Counter(ip_addresses).items():
    print("    {} tasks on {}".format(num_tasks, ip_address))


@ray.remote
def get_requests_version():
    return requests.__version__


print("requests version:", ray.get(get_requests_version.remote()))
