# Lexical Feature Selection
This tool was created as a first pass filter on Open Alex articles, to reduce the amount of articles that we send to zero-shot LLM classification.

It takes as input a large amount of LLM-classified articles (we ran it on __) to extract n-grams (1 to 3) based on titles and abstracts. It then determines the log-likelihood ratio score of each gram (based on ___`s methodology), which isolates terms strongly discriminatory between positive and negative. We finally greedily output a filter of words that cover a minimum percentage of all ground truth positives.

Applying the filter to the set of articles that we wish to reduce the size of can be done by running:

We tested a filter created for articles on migration on a random sample of 3900 unclassified article, and it achieved a volume reduction of 1/3. After classifying them, we got the following metrics:

|Actual \\ Predicted | Positive | Negative |
|----------------|----------|----------|
| **Positive** | 1194 | 1279 |
| **Negative** | 85 | 1349 | 

Precision: 0.4828
Recall: 0.9335
Accuracy: 0.65

## Parameters
Percentage of positives reached:
Minimum lift ratio:

## Running

## Improvements

