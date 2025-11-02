# Description

After working with torch for a while, I converged onto a few design patterns that culminated in this template repo. It supports the following. 
1. Modularize everything so that you can define custom models, optimizers, metrics, and datasets. 
2. Support training on CPU, GPUs, and distributed training on multiple GPUs. 
3. Save all stdout/stderr logs, metrics, models, and optimizer checkpoints, with the ability to continue from a previous checkpoint. It also logs all metrics onto Weights & Biases (wandb). 
4. Running a study (a set of trials) by generating trial config files and commands with `make.py`. 

# Research Guideline 

## Initial Setup

You probably have some models in mind. Start with 1 GPU. The next thing is to determine 
1. the proper batch size. Start with a batch size of 1 with 1 GPU. Increase by a factor of 2 until you see diminishing returns in the time it takes per epoch. Keep increasing the batch size until the backprop per batch starts increasing. 
2. the proper optimizer. Start with the most popular optimizer for this field, e.g. Adam or SGD. 

Then, start profiling with `cProfile` to see if there are any quick optimizations you can make. 

## Running Studies 

Our configuration files consist of the hyperparameters $H = (S, N, C) \in \mathcal{H} = \mathcal{S} \times \mathcal{N} \times \mathcal{C}$. Our hyperparameters can be partitioned into 
1. *Scientific Hyperparameters*. These are the main variables of interest that you want to tune. 
2. *Nuisance Hyperparameters*. These are ones that you should be optimizing over for every set of scientific HPs.
3. *Constant Hyperparameters*. These are ones that you want to keep constant. 

A **trial** is simply a run over some $H \in \mathcal{H}$. A **study** is a set of trials over our scientific hyperparameters, where the nuisance hyperparams are optimized over some loss $\ell$. 

$$
   \{H = (S, N^\ast(S), C) \mid S \in \mathcal{S}, N^\ast (S) = \mathrm{argmin}_N \ell(S, N, C)\}
$$

Therefore, each evaluation of a set of scientific parameters must be optimized over a large enough set of trials. We should try to ensure 
1. We have enough runs over the nuisance parameters to make accurate judgements. 
2. We are able to identify some runs where the run diverges (e.g. training becomes unstable, resulting in nan loss values). 