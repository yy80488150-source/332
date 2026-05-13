import torch
from torch.utils.data import Dataset


PAD = 0
BOS = 1
EOS = 2
UNK = 3


class MorphDataset(Dataset):

    def __init__(self,examples,stoi):
        self.examples = examples
        self.stoi = stoi

    # transfer word to id number other return UNK
    # Example:
    # input ["w", "a", "l", "k"]
    # output [10, 11, 12, 13]
    def encode(self, tokens):

        return [
            self.stoi.get(t, UNK)
            for t in tokens
        ]

    # return dataset length
    def __len__(self):
        return len(self.examples)

    # get number of index dataset and deal with it 
    def __getitem__(self, idx):

        # split a data
        # Example:
        #("walk", "PST", "walked")
        # lemma = "walk"
        # feat = "PST"
        # target = "walked"
        lemma, feat, target = self.examples[idx]

        # split a word and combine them together
        # Example:
        # src =
        # ["<lemma>","w","a","l","k","<feat>","P","S","T"]
        src = (
            ["<lemma>"]
            + list(lemma)
            + ["<feat>"]
            + list(feat)
        )

        # split the target word as well 
        # Example:
        # ["w", "a", "l", "k", "e", "d"]
        tgt = list(target)

        # encode src
        src_ids = self.encode(src)

        # add BOS at the bengining
        tgt_input = [BOS] + self.encode(tgt)

        # add EOS at the end
        tgt_output = self.encode(tgt) + [EOS]

        return (
            torch.tensor(src_ids),
            torch.tensor(tgt_input),
            torch.tensor(tgt_output)
        )