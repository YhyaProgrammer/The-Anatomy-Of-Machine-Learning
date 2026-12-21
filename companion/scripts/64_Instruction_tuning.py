# The Anatomy of Machine Learning  /  Instruction tuning

# 64A   Prepare a tiny local GPT
import torch
from transformers import GPT2Config,GPT2LMHeadModel
torch.manual_seed(6)
torch.set_num_threads(1)
cfg = GPT2Config(vocab_size=8,n_positions=8,n_embd=24,
    n_layer=1,n_head=2,bos_token_id=0,eos_token_id=7,
    attn_pdrop=0.,resid_pdrop=0.,embd_pdrop=0.)
m = GPT2LMHeadModel(cfg)
words = ["user","ready","damaged","assistant",
         "ship","inspect","hold","end"]
ids = torch.tensor([[0,1,3,4,7],[0,2,3,5,7],
                    [0,1,3,4,7],[0,2,3,5,7]])
labels = ids.clone()
labels[:,:3] = -100
print(labels[0].tolist())

# 64B   Change the objective and inspect both replies
def train(target,n,lr):
    m.train()
    opt = torch.optim.AdamW(m.parameters(),lr=lr)
    for _ in range(n):
        opt.zero_grad()
        cost = m(input_ids=ids,labels=target).loss
        cost.backward()
        opt.step()
    print(round(cost.item(),4))
train(ids,12,.01)
train(labels,50,.005)
m.eval()
with torch.no_grad():
    scores = m(input_ids=ids[:2,:3]).logits[:,-1]
    print([words[i] for i in scores.argmax(-1).tolist()])

# 64C   Save a working base and change one policy
from peft import LoraConfig, get_peft_model, PeftModel
m.save_pretrained("status_base")
copy = GPT2LMHeadModel.from_pretrained("status_base")
cfg_lora = LoraConfig(r=4,lora_alpha=8,fan_in_fan_out=True,
    target_modules=["c_attn","c_proj"],task_type="CAUSAL_LM")
tuned = get_peft_model(copy,cfg_lora)
new_labels = labels.clone()
new_labels[1::2,3] = 6
new_ids = ids.clone()
new_ids[1::2,3] = 6
weights = [p for p in tuned.parameters() if p.requires_grad]
opt = torch.optim.AdamW(weights,lr=.01)
print(sum(p.numel() for p in weights))
print(sum(p.numel() for p in m.parameters()))

# 64D   Verify the saved change in a fresh model
tuned.train()
for step in range(80):
    opt.zero_grad()
    err = tuned(input_ids=new_ids,labels=new_labels).loss
    err.backward()
    opt.step()
tuned.eval()
tuned.save_pretrained("status_change")
base = GPT2LMHeadModel.from_pretrained("status_base")
loaded = PeftModel.from_pretrained(base,"status_change")
loaded.eval()
with torch.no_grad():
    def reply(model):
        return model(input_ids=ids[:2,:3]).logits[:,-1]
    print([words[i] for i in reply(loaded).argmax(1).tolist()])
    print(torch.allclose(reply(tuned),reply(loaded),atol=1e-5))

# 64X   Did it learn to rely on the status?
for v in [1,2,5,6]:
    value = m(torch.tensor([[0,v,3]])).logits[0,-1].softmax(0)[4].item()
    print(v, round(float(value), 4))
