# 0 Motivation
We'll use [Pytorch](https://pytorch.org) one of the many Deep Learning Libraries on the market. To this end we'll work in python for the Machine Learning part of the exercises.

# 1 - Install Python

First check if python is intalled by running
`$ python --version`
or if you believe `Python 3.X` is installed
`$ python3 --version`

> Note: It is recommended to use `Python 3.10` or higher in order to maximize the compatibility with the latest version of the packages you'll be using in the excercise sheets. A useful tip is to create an alias `python=python3` in your `.bashrc` file in order to always use `Python3` without the need to explicitly typing  it. 

If the commands work, jump to section 2. 
Otherwise run the following command depending on your OS

## MacOS

### if you haven't done so yet, install Homebrew
`$ /bin/bash -c "$(curl -fsSL https://raw.githubusercontent.com/Homebrew/install/HEAD/install.sh)"`

### install python using brew
`$ brew install python` 

## Linux (Debian/Ubuntu)

### update package list before installing Python

`$ sudo apt update`

### install python running the following command

`$ sudo apt install python3`

## Windows

### install python running the following command
`$ choco install python`

After python has been installed rerun `$ python3 --version` to make sure averything has been installed correctly.

# 2 - Create a virtual environment and install packages

### install library `virtualenv`
`$ pip3 install virtualenv`

### call module `venv` with the name for your environment
`$ python3 -m venv venv-name`

### activate the created environment
`$ source venv-name/bin/activate`
    
### install the packages
`(venv-name) user@host: pip3 install -U -r  requirements.txt`


# 3 - Add a Virtual Environment to Jupyter Kernel Lists

When working with ipython notebooks, you can use an existing virtual environment and install it as a jupyter kernel. 
This way, your local jupyter kernel will use the python interpreter from the environment you created along with all the packages you installed therein. 
To do this, you first have to activate your environment (skip this step if the environment is already activated):

### activate the created environment
`$ source venv-name/bin/activate`

### install IPython Kernel 
`$ pip3 install ipykernel`

> Install the IPython kernel within your virtual environment. This package allows Jupyter to recognize your virtual environment as a kernel option

### register virtual environment as a Jupyter Kernel
`$ python3 -m ipykernel install --user --name=venv-name --display-name "My Virtual Environment"`      

> Replace `venv-name` with the name of your virtual environment and **"My Virtual Environment"** with the display name you want to appear in Jupyter.

### open the jupyter notebook

> Once you went through all these steps you can open your Jupyter notebook using an IDE such as [vscode](https://code.visualstudio.com) or [pycharm](https://www.jetbrains.com/pycharm/).
