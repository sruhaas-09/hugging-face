from transformers import pipeline

classifier=pipeline(task='sentiment-analysis',
                    model="distilbert/distilbert-base-uncased-finetuned-sst-2-english")

text = "I love learning Hugging Face!"

result = classifier(text)

print(result)