# Recurrent Networks in Keras: SimpleRNN vs LSTM vs GRU

Experiments with recurrent neural networks in Keras on two tasks:

1. **Tweet sentiment** (three classes) on the [First GOP Debate Twitter Sentiment](https://www.kaggle.com/datasets/crowdflower/first-gop-debate-twitter-sentiment) dataset: a leak-free comparison of SimpleRNN, LSTM and GRU, plus earlier experiments with optimizers and regularisation.
2. **Tourism forecasting** (draft): predicting monthly tourist arrivals in Thai provinces with an LSTM.

## Main result: SimpleRNN vs LSTM vs GRU

The three models share the same architecture (256-d embedding, one recurrent layer of 128 units with dropout and L2, Dense(64), softmax) and the same training setup (Adam, class weights, early stopping). The data are split 80/20 **before** any resampling, so the test set (2,775 tweets) keeps the natural class distribution: 62% negative, 22% neutral, 16% positive.

| Model | Accuracy | Macro F1 | F1 negative | F1 neutral | F1 positive |
|---|---|---|---|---|---|
| LSTM | 62.13% | 0.559 | 0.739 | 0.447 | 0.491 |
| GRU | 59.39% | 0.538 | 0.714 | 0.410 | 0.490 |
| SimpleRNN | 55.57% | 0.486 | 0.682 | 0.427 | 0.350 |
| *Always predict "negative"* | *62.05%* | *0.255* | | | |

Notebook: [`notebooks/sentiment/01_rnn_lstm_gru_comparison.ipynb`](notebooks/sentiment/01_rnn_lstm_gru_comparison.ipynb)

**Reading the numbers**

- LSTM is the best model on macro F1, and GRU is close behind. SimpleRNN is clearly weakest, especially on the positive class.
- On accuracy, none of the models beats the majority-class baseline (62.05%), because the test set is dominated by negative tweets. The class-weighted models trade some negative-class accuracy for better recall on the minority classes, which is why macro F1 is the fairer metric here.
- One run per model with a single split, so the differences between LSTM and GRU should not be over-interpreted.

## Earlier experiments and a data leakage lesson

The notebooks in [`notebooks/sentiment/earlier_experiments_resampling_leak`](notebooks/sentiment/earlier_experiments_resampling_leak) report test accuracies of 88% to 94% (bidirectional SimpleRNN, LSTM and GRU with different optimizers and regularisers, plus three metadata features). **Those numbers are not valid.** The minority classes were balanced by repeating tweets before the train/test split, so the same tweet ends up in both the training and the test set, and the models partly memorise the test data. When the split is done first (the main notebook), accuracy falls to 56-62%.

The notebooks are kept to document the optimizer and regulariser comparison and the mistake. `02_bilstm_undersampling_rerun_needed.ipynb` rebuilds the bidirectional LSTM with undersampling instead (no duplicated tweets); its saved run failed because the dataset was not attached, so it has no results yet.

| Experiment (leaky, for reference only) | Reported accuracy |
|---|---|
| Bi-SimpleRNN, SGD + momentum | 88.52% |
| Bi-LSTM, Adam + L2 / Adam + L1 | 92.78% / 92.58% |
| Bi-LSTM, SGD with momentum / RMSprop + L2 | 91.67% / 90.96% |
| Bi-LSTM, plain SGD + L2 | 48.54% |
| Bi-GRU, Adam + L2 / SGD with momentum | 93.53% / 93.61% |

## Time series draft

[`notebooks/time_series/06_tourism_forecasting_draft.ipynb`](notebooks/time_series/06_tourism_forecasting_draft.ipynb) predicts the next month's log tourist count in a province from the previous six months (log tourists, occupancy rate, log revenue) on the Thailand Domestic Tourism Statistics dataset (Kaggle, 2019-2023). It is an unfinished draft:

- only the LSTM is trained; SimpleRNN and GRU are defined but not run;
- the train/test split cuts the stacked per-province sequences at 80%, so the test set contains the last provinces in the data, not a later period;
- there is no naive baseline (for example "same as last month"), so the test MSE cannot be judged;
- missing values are filled with 0.

## Repository structure

```
.
├── notebooks/
│   ├── sentiment/
│   │   ├── 01_rnn_lstm_gru_comparison.ipynb            # main, leak-free
│   │   ├── 02_bilstm_undersampling_rerun_needed.ipynb
│   │   └── earlier_experiments_resampling_leak/        # inflated metrics, kept for transparency
│   └── time_series/
│       └── 06_tourism_forecasting_draft.ipynb
├── requirements.txt
└── README.md
```

## How to run

Notebooks were run on Kaggle (Tesla P100 GPU). To run them elsewhere:

```bash
pip install -r requirements.txt
export DATA_DIR=/path/to/dataset/folder     # the folder that holds Sentiment.csv (or the tourism parquet file)
jupyter notebook notebooks/sentiment/01_rnn_lstm_gru_comparison.ipynb
```

Comments and printed output in the notebooks are in Russian.

## Possible next steps

- Re-run the undersampling notebook and add stratified k-fold evaluation.
- Compare with a simple baseline (TF-IDF + logistic regression), which is often strong on short texts.
- Finish the time series part: time-based split, naive baseline, and all three recurrent layers.

## Author

Darya Novikova, [@drflk28](https://github.com/drflk28)
