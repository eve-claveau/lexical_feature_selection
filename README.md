# Lexical Feature Selection
This tool was created as a first pass filter on Open Alex articles, to reduce the amount of articles that we send to zero-shot LLM classification.

It takes as input a large amount of articles (we ran it on __), extracts n-grams (1 to 3) based on titles and abstracts, a determines the log likelihood score of each gram. We then greedily output a filter of words that cover a maximum of all positive articles.

Applying the filter is easily done by running:

## Parameters
Percentage of positives reached:
Minimum lift ratio:
