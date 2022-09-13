# Introduction
Since the Sherlock system doesn't provide the latest version of PyTorch, and the older version of PyTorch leads to compatibility issues if a newer version of PyTorch-lightning or torch-scatter is installed, we encourage users to install PyTorch following this guide instead of using the one provided by Sherlock.

Limit disk space.

For commands starting with a `$` symbol, you should run it in the bash directly (of course, delete the `$` symbol after copy-paste). For commands starting with `>>>`, you should run them in the python terminal, of course, remove `>>>` before running.

See [here](https://www.sherlock.stanford.edu/docs/software/list/) for a complete list of modules provided by Sherlock. 
# Deployment Procedure
1. `$ ml python/3.9.0` or a later version of `python` module provided [here](https://www.sherlock.stanford.edu/docs/software/list/)
2. `$ cd
2. `$ python3 -m venv torch-env`
3. `$ source ./torch-env/bin/activate`, you should see an additional `(torch-env)` in your terminal.
3. `which pip3`
4. `pip3 install numpy termcolor scikit-learn pandas tabulate matplotlib seaborn pytorch-lightning` 
1. Request a computing node instance with GPU.
2. Run `$ nvidia-smi` to check the CUDA version, the screenshot below is an example output with CUDA version 11.7.
<img width="794" alt="image" src="https://user-images.githubusercontent.com/22979098/190024945-ee64f74c-f87c-45e7-add6-9c82a0d5c08c.png">

# Using the Environment After Completing Deployment
1. 

# Troubleshooting
You should use the `--no-cache` flags to download fresh copy from the Internet.