##In this project I use python version 3.10.11 and windows system

##You can download python 3.10.11 in the file and use venv version in powershell input:

        Set-ExecutionPolicy -Scope CurrentUser RemoteSigned

        Then input 'Y' to create the venv version

##Go to the download project path: 

         cd (file path)

##Create virtual environment:

         python -m venv venv

##Activate the environment:

         venv\Scripts\Activate.ps1

##Install torch and numpy(Optional):

         pip install torch
         pip install numpy

##Training model:

         python train.py

##File structure
project/
│
├── data/
    ├── fin.trn
    ├── fin.dev
    ├── fin.tst
    ├── eng.trn
    ├── eng.dev
    ├── eng.tst
├── dataset.py
├── seq2seq_transformer.py
├── train.py
├── evaluate.py
├── generate.py
└── README.txt

##Notice:
        If you want to change the training dataset into English, please find the code in train.py, and change the code following:

                  train_examples = load_data("data/fin.trn")
                  dev_examples   = load_data("data/fin.dev")
                  test_examples  = load_data("data/fin.tst")

	  to:

                  train_examples = load_data("data/eng.trn")
                  dev_examples   = load_data("data/eng.dev")
                  test_examples  = load_data("data/eng.tst")

