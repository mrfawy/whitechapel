.PHONY: help
help: ## Show this help
	@egrep -h '\s##\s' $(MAKEFILE_LIST) | sort | awk 'BEGIN {FS = ":.*?## "}; {printf "\033[36m%-20s\033[0m %s\n", $$1, $$2}'

env_create: ## create conda env
	conda env create -f environment.yml

env_remove: ## remove conda env 
	conda env remove -n chapel

env_update: ## if env is created already but we changed environment.yml
	conda env update -f environment.yml --prune

watch:
	python rlib_train.py --watch

train_local:

	python rlib_train.py

train_remote:
	# export RAY_ADDRESS="http://127.0.0.1:8265" ; ray job submit --no-wait --runtime-env-json '{"conda":"chapel"}' --working-dir .  -- python rlib_train.py
	export RAY_ADDRESS="http://127.0.0.1:8265" ; ray job submit  --runtime-env-json '{"conda":"chapel"}' --working-dir .  -- python rlib_train.py --remote

test: ## Run unit test cases
	pytest tests 
clean: ## remove temp expermient data
	mkdir -p logs
	mkdir -p report
	rm -rf lightning_logs/*
	rm -rf logs/*


tb_local: ## Start tensorboard (run it only on master node)
	tensorboard --logdir=~/ray_results/

tb_tun: ## tunnel  tensorboard to your local mc ( you may need to change the node to reflect master, pv08 by default)
	ssh pv02 -L 6006:127.0.0.1:6006

