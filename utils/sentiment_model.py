from transformers import pipeline

# Pretrained sentiment model

classifier = pipeline(
    'sentiment-analysis',
    model='distilbert-base-uncased-finetuned-sst-2-english'
)



def predict_sentiment(text):

    result = classifier(text)[0]

    label = result['label']

    score = result['score']

    return label, score