from transformers import AutoTokenizer
from transformers import AutoModelForMaskedLM
import torch
import torch.nn.functional as F
model_name = "bert-base-uncased"

tokenizer=AutoTokenizer.from_pretrained(model_name)
model=AutoModelForMaskedLM.from_pretrained(model_name)

text = "The capital of France is [MASK]."

inputs=tokenizer(text,return_tensors="pt")
print(inputs)

with torch.no_grad():
    outputs=model(**inputs)

print(outputs)
print(f"keys:{outputs.keys()}")

mask_token_index=torch.where(inputs["input_ids"] == tokenizer.mask_token_id)[1]# here we give 1 because we only need the column because it is a single sentence we need only postion where it is in the sentense  not which senetense or row info  
#in simple words torch.where gives both row and column info
print(mask_token_index)

print(f"logits:{outputs.logits}")
mask_token_logits = outputs.logits[0, mask_token_index, :]
#the dimension of a logits token is 3d =(batch_size, token_position,vocab_size)
print(mask_token_logits)
top_tokens = torch.topk(
    mask_token_logits,
    5,
    dim=1
)
#here dim=1 saying that compute column wise because here row is one and we need select topk form that column and dim=0 means row 

print(top_tokens)
probabilities = F.softmax(mask_token_logits, dim=1)

# Top 5 predictions
top_probs, top_indices = torch.topk(probabilities, k=5, dim=1)

print("=" * 60)
print("Top 5 Predictions")
print("=" * 60)

for prob, token_id in zip(top_probs[0], top_indices[0]):

    # Convert token id to word
    predicted_word = tokenizer.decode([token_id]).strip()

    # Create completed sentence
    completed_sentence = text.replace(tokenizer.mask_token, predicted_word)

    print(f"Sentence    : {completed_sentence}")
    print(f"Word        : {predicted_word}")
    print(f"Probability : {prob.item()*100:.4f}%")
    print("-" * 60)
