import torch

from seq2seq_transformer import *

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def greedy_decode(model,src,stoi,itos,max_len=64):

    # change to evaluation model
    model.eval()

    # add src list with tensor and add batch dimension
    src = torch.tensor(src).unsqueeze(0).to(DEVICE)

    generated = [stoi["<bos>"]]

    with torch.no_grad():
        
        # generate encoder_outputs
        encoder_outputs = model.encoder(src)

        # avoid out maxlength
        for _ in range(max_len):

            tgt = torch.tensor(generated).unsqueeze(0).to(DEVICE)

            # generate encoder_outputs
            decoder_outputs = model.decoder(tgt,encoder_outputs)

            # change hidden states to logits
            logits = model.lm_head(decoder_outputs)

            # generate next word by the max percentage token
            next_token = logits[0, -1].argmax().item()

            #add generated word to generate list 
            generated.append(next_token)

            #word generate finish then stop
            if next_token == stoi["<eos>"]:
                break

    return "".join([
        itos[i]
        for i in generated
        if i > 3
    ])