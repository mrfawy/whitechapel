import ray


def main():
    import cust_env.rlib_train as rl

    ray.shutdown()
    ray.init(address="auto")
    rl.train()
    ray.shutdown()


if __name__ == "__main__":
    print("whooaaa, inside ray!!============")
    main()
