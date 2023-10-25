.PHONY: help
help: ## Show this help
	@egrep -h '\s##\s' $(MAKEFILE_LIST) | sort | awk 'BEGIN {FS = ":.*?## "}; {printf "\033[36m%-20s\033[0m %s\n", $$1, $$2}'

env_create: ## create conda env
	conda env create -f environment.yml

env_remove: ## remove conda env 
	conda env remove -n chapel

env_update: ## if env is created already but we changed environment.yml
	conda env update -f environment.yml --prune

train:
	#export PYTHONPATH=$(pwd)
	python cust_env/rlib_train.py
watch:
	python cust_env/rlib_train.py --watch

ray_submit: 

	# export RAY_ADDRESS="http://127.0.0.1:8265" ; ray job submit --no-wait --runtime-env environment.yml --working-dir . -- python ray_cluster/ray_job.py
	export RAY_ADDRESS="http://127.0.0.1:8265" ; ray job submit --runtime-env-json '{"conda":"environment.yml"}' --working-dir .  -- python ray_run.py

test: ## Run unit test cases
	pytest tests 
clean: ## remove temp expermient data
	mkdir -p logs
	mkdir -p report
	rm -rf lightning_logs/*
	rm -rf logs/*



tb: ## Start tensorboard (run it only on master node)
	tensorboard --logdir=lightning_logs

tb_tun: ## tunnel  tensorboard to your local mc ( you may need to change the node to reflect master, pv08 by default)
	ssh pv08 -L 6006:127.0.0.1:6006


#sync: 
#rsync -avzP dataset  pv04:semi/   
#rsync -avzP models pv04:semi/ 
