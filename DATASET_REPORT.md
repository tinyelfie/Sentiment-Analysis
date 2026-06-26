# Twitter Sentiment Dataset Report

## Scope

This report studies the two CSV files in the `dataset` folder:

- `twitter_final_Dataset.csv`
- `twitter_cleared_Dataset.csv`

Both files contain the same three columns:

| Column | Meaning |
| --- | --- |
| unnamed index column | Sequential row id from `0` to `1725690` |
| `tweet` | Tweet text |
| `sentiment` | Binary sentiment label |

The two files have the same number of rows and the same label sequence. The `twitter_cleared_Dataset.csv` file appears to be a cleaned derivative of `twitter_final_Dataset.csv`.

## File Summary

| File | Size | Rows | Columns | Index Range |
| --- | ---: | ---: | ---: | --- |
| `twitter_final_Dataset.csv` | 134.20 MB | 1,725,691 | 3 | `0` to `1725690` |
| `twitter_cleared_Dataset.csv` | 136.78 MB | 1,725,691 | 3 | `0` to `1725690` |

Although the cleared file removes Twitter handles and line breaks, it is slightly larger because most rows appear to have gained a trailing space and some empty tweets were converted to the literal text `nan `.

## Sentiment Label Distribution

The dataset is almost perfectly balanced.

| Sentiment | Count | Percentage |
| --- | ---: | ---: |
| `0` / `0.0` | 853,808 | 49.48% |
| `1` / `1.0` | 871,883 | 50.52% |
| Total | 1,725,691 | 100.00% |

Interpretation:

- `0` appears to represent negative sentiment.
- `1` appears to represent positive sentiment.
- In `twitter_final_Dataset.csv`, labels are mixed between integer-like strings (`0`, `1`) and float-like strings (`0.0`, `1.0`).
- In `twitter_cleared_Dataset.csv`, labels are consistently float-like strings (`0.0`, `1.0`).
- Numerically, the labels match row-for-row across both files.

## Relationship Between the Two Files

The two datasets are aligned by row index. Every row has the same sentiment label in both files.

| Comparison | Result |
| --- | ---: |
| Rows compared | 1,725,691 |
| Same sentiment labels | 1,725,691 |
| Exact same tweet text | 0 |
| Same tweet after trimming whitespace | 1,677,887 |
| Same after removing mentions from final text and trimming | 1,702,791 |

Key differences:

- `twitter_final_Dataset.csv` contains original-style tweets with mentions such as `@Microsoft`, `@EAHelp`, and `@PlayStation`.
- `twitter_cleared_Dataset.csv` removes Twitter handles.
- `twitter_cleared_Dataset.csv` collapses embedded newlines into single-line text.
- `twitter_cleared_Dataset.csv` usually adds a trailing space at the end of the tweet.
- URLs and `pic.twitter.com/...` references are mostly retained.
- Hashtags are retained.
- Offensive language and sensitive content are retained.

Example transformation:

| Final Text | Cleared Text |
| --- | --- |
| `@Microsoft Why do I pay for WORD when it functions so poorly on my @SamsungUS Chromebook?` | `Why do I pay for WORD when it functions so poorly on my Chromebook?` |
| `Thank you @EAMaddenNFL!! New TE Austin Hooper ... #Browns | @AustinHooper18 pic.twitter.com/...` | `Thank you New TE Austin Hooper ... #Browns | pic.twitter.com/...` |

## Text Length Statistics

| Metric | Final Dataset | Cleared Dataset |
| --- | ---: | ---: |
| Minimum characters | 0 | 0 |
| Mean characters | 70.07 | 70.65 |
| Median characters | 62 | 63 |
| 95th percentile characters | 132 | 133 |
| Maximum characters | 727 | 728 |
| Mean words | 13.98 | 13.93 |
| Median words | 13 | 13 |
| 95th percentile words | 27 | 27 |
| Maximum words | 198 | 198 |

Observations:

- Most tweets are short, with a median of about 13 words.
- Some entries are much longer than standard tweets, reaching more than 700 characters and nearly 200 whitespace-separated tokens.
- This suggests the dataset may include multi-line posts, concatenated text, imported records from nonstandard sources, or tweets captured after preprocessing artifacts.

## Content Features

| Feature | Final Dataset | Cleared Dataset |
| --- | ---: | ---: |
| Rows containing mentions | 30,835 | 0 |
| Total mentions | 55,237 | 0 |
| Rows containing URLs / `pic.twitter.com` links | 6,077 | 6,064 |
| Total URLs / `pic.twitter.com` links | 6,156 | 6,139 |
| Rows containing hashtags | 235 | 235 |
| Total hashtags | 385 | 385 |
| Rows containing embedded newlines | 16,615 | 0 |
| Rows containing non-ASCII characters | 30,082 | 30,069 |
| Rows with likely mojibake / encoding artifacts | 5,633 | 5,585 |

The cleared file successfully removes mentions and line breaks, but it does not fully normalize the text. URLs, hashtags, emojis, non-ASCII text, and mojibake-like artifacts remain.

Examples of likely encoding artifacts visible in the data:

- `ðŸ™„` where an emoji was likely intended.
- `Iâ€™ve`, `isnâ€™t`, and similar sequences where apostrophes or quotation marks were likely decoded incorrectly.

These artifacts may harm model quality unless normalized.

## Missing, Empty, and Placeholder Text

| Issue | Final Dataset | Cleared Dataset |
| --- | ---: | ---: |
| Empty tweet strings | 361 | 11 |
| Duplicate extra rows | 29,399 | 30,459 |
| Unique tweet strings | 1,696,292 | 1,695,232 |

Important detail:

- In the final dataset, 361 rows have an empty tweet.
- In the cleared dataset, many of those empty tweets appear as the literal string `nan `.
- Some rows become blank or near-blank after mention removal. For example, a tweet containing only `@Borderlands` becomes an empty string or whitespace.

This means the cleared dataset should not be treated as fully ready for modeling without another cleaning pass.

## Duplicate Analysis

The datasets contain a modest number of duplicate tweet texts.

| File | Unique Tweet Texts | Duplicate Extra Rows | Duplicate Rate |
| --- | ---: | ---: | ---: |
| `twitter_final_Dataset.csv` | 1,696,292 | 29,399 | 1.70% |
| `twitter_cleared_Dataset.csv` | 1,695,232 | 30,459 | 1.77% |

The cleared dataset has slightly more duplicates because removing mentions can collapse different original tweets into the same cleaned text.

Top duplicate examples include:

- Empty string in the final dataset: 361 occurrences.
- `nan ` in the cleared dataset: 361 occurrences.
- Short generic phrases such as `Interesting ` and `Wow ` occur many times in the cleared dataset.

Duplicates are not necessarily wrong, but they can inflate validation performance if the same text appears in both training and test splits.

## Data Quality Concerns

1. Encoding problems  
   The data contains mojibake-like text such as `Iâ€™ve` and `ðŸ™„`. These should be fixed before serious NLP modeling.

2. Placeholder `nan ` text  
   The cleared file contains `nan ` as tweet content. This should be treated as missing text, not as an actual tweet.

3. Remaining URLs  
   `pic.twitter.com/...` and other URL-like strings remain in both files. Depending on the modeling goal, they should be removed, replaced with a `<URL>` token, or kept intentionally.

4. Trailing whitespace  
   The cleared file appears to add trailing spaces broadly. Text should be stripped before tokenization.

5. Duplicate rows  
   Duplicates should be handled before splitting the data. Splitting first can place duplicate or near-duplicate tweets into both train and test sets.

6. Very long tweets  
   Some entries are much longer than normal tweets. These should be inspected or clipped according to the model architecture.

7. Sensitive and offensive content  
   The dataset includes offensive language, disturbing jokes, and potentially harmful content. This is common in social-media sentiment data, but it should be considered when presenting examples, demos, or downstream applications.

## Modeling Recommendations

For sentiment analysis, use `twitter_cleared_Dataset.csv` as the starting point because it already removes mentions and collapses newlines. However, apply an additional cleaning step before training:

1. Convert sentiment labels to integer values: `0` and `1`.
2. Strip leading and trailing whitespace from all tweets.
3. Convert literal `nan`, `nan `, empty strings, and whitespace-only strings to missing values.
4. Drop rows with missing tweet text.
5. Decide how to handle URLs:
   - remove them, or
   - replace them with a normalized token such as `<URL>`.
6. Normalize encoding artifacts if possible.
7. Optionally normalize repeated whitespace.
8. Deduplicate before train/test splitting.
9. Use a stratified split because the task is binary classification.
10. Track preprocessing choices carefully, because removing mentions, URLs, hashtags, and emojis can change the signal available to the model.

## Recommended Dataset Choice

Use `twitter_cleared_Dataset.csv` for most model training experiments, but only after extra cleaning.

Use `twitter_final_Dataset.csv` if the goal is to study raw Twitter-style text or compare the effect of preprocessing. It preserves mentions and embedded newlines, so it is closer to the original social-media format.

## Conclusion

The dataset is large and well balanced for binary sentiment classification, with 1.7 million labeled examples and near-even positive/negative distribution. The two files are row-aligned versions of the same dataset: the final file is closer to raw Twitter text, while the cleared file removes handles and line breaks.

The data is useful, but not fully clean. Before training or evaluation, the biggest improvements would come from stripping whitespace, removing or standardizing missing text, fixing encoding artifacts, deciding how to treat URLs, and deduplicating before splitting. With those steps, the dataset should be a strong base for sentiment-analysis experiments.
