## Guideline 

After working with torch for a while, I converged onto a few design patterns that culminated in this template repo. It supports the following. 
1. Modularize everything so that you can define custom models, optimizers, metrics, and datasets. 
2. Support training on CPU, GPUs, and distributed training on multiple GPUs. 
3. Save all stdout/stderr logs, metrics, models, and optimizer checkpoints, with the ability to continue from a previous checkpoint. 
4. Running a study (a set of trials) by generating trial config files and commands with `make.py`. 