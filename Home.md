# Description

After working with torch for a while, I converged onto a few design patterns that culminated in this template repo. It supports the following. 
1. Modularize everything so that you can define custom models, optimizers, metrics, and datasets. 
2. Support training on CPU, GPUs, and distributed training on multiple GPUs. 
3. Save all stdout/stderr logs, metrics, models, and optimizer checkpoints, with the ability to continue from a previous checkpoint. 
4. Running a study (a set of trials) by generating trial config files and commands with `make.py`. 

# Research Guideline 

## 

You probably have some models in mind. The next thing is to determine 
1. the proper batch size. Start with a batch size of 1 with 1 GPU. Increase by a factor of 2 until you see diminishing returns in the time it takes per epoch. Keep increasing the batch size until the backprop per batch starts increasing. 
2. the proper optimizer. Start with the most popular optimizer for this field, e.g. Adam or SGD. 
