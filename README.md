# Lexical Feature Selection
This tool acts as a first pass filter on Open Alex articles, to reduce the amount of articles that sent to zero-shot LLM classification.

It takes as input a large amount of LLM-classified articles (we ran it on 846536) to extract n-grams (1 to 3) based on titles and abstracts. It then determines the log-likelihood ratio score of each gram (based on [King, Lam and Robert's methodology](references/Computer-Assisted Keyword and Document Set Discovery from Unstructured Text - King-ComputerAssistedKeywordDocument-2017.pdf)), which isolates terms strongly discriminatory between positive and negative. We finally greedily output a filter of words that cover a minimum percentage of all ground truth positives (for example, aiming to cover 90% of all articles that were classified on migration). This filter can then be applied to the set of articles we wish to reduce the size of.

We tested a filter created for articles on migration on a random sample of 3,900 unclassified article, and it achieved a volume reduction of around 1/3. After classifying them, we got the following metrics:

|Predicted \\ Actual | Positive | Negative |
|----------------|----------|----------|
| **Positive** | 1194 | 1279 |
| **Negative** | 85 | 1349 | 

Precision: 0.4828
Recall: 0.9335
Accuracy: 0.65

## Dependencies
Install the requirements with:
```bash
pip install -r requirements.txt
```

## Usage
### Parameters
- Minimum lift ratio: measures how much more likely an n-gram is to appear in positive articles compared to negative ones. A high lift-ratio keeps only the more strongly discriminatory terms. In our tests, 2 worked well, but the ideal value depends on your dataset and how many false positives you are willing to pass through.
- Target coverage: The minimum percentage of ground-truth positive articles the final filter must match. In our tests, we used 90%.

### Creating the filter
From the repository root, run:
```bash
python3 multilingual_klr.py <path_to_classified_csv> <percentage_to_cover> <minimum_lift_ratio>
```
For example:
```
python3 multilingual_klr.py data/all_classified.csv 90 2.0
```

The n-grams will be in [results/ngram_distribution_table.csv](results/ngram_distribution_table.csv) and the filter will be in [optimal_greedy_filters.csv](optimal_greedy_filters.csv). 

### Applying the filter
To apply the filter on an HPC cluster, run:
```bash
sbatch src/run_filter.sh <path_to_filter.csv> <path_to_large_input.csv> [output.csv]
```
How it works: [run_filter.sh](src/run_filter.sh) calls [apply_filter.py](src/apply_filter.py), which reads the large CSV into chunks and keeps only the rows containing at least one whole-word from the filter.  

The final csv of reduced size will be in the specified output path.


