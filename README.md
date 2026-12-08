# Phishing Website Detection: Hybrid LSTM + ANN with a Simulated HDFS

Detects phishing URLs with two neural networks whose outputs are averaged: an LSTM that reads the URL as a character/token sequence, and an ANN that reads a few hand-built URL features. The training data is stored through `MiniHDFS`, a small Python simulation of HDFS block storage with replication. A Streamlit app lets a logged-in user paste a URL and pick LSTM, ANN, or Hybrid.

## How it works

**MiniHDFS (`train2.py`)**
- Splits the dataset CSV into blocks of 100,000 rows.
- Stores each block on 2 of 3 simulated DataNodes (local folders `node_0` to `node_2`), so a lost block can be recovered from its replica.
- `write_file()` splits and stores the data. `retrieve_full_data()` rebuilds the DataFrame and skips empty or corrupted blocks.

**Preprocessing**
- Labels: `phishing` = 1, `legitimate` = 0.
- ANN features: URL length, has `https`, has `@`, has `-`. Scaled with `StandardScaler`.
- LSTM input: Keras `Tokenizer` (5,000 words), padded to length 100.
- 80/20 train/test split (`random_state=42`).

**Models** (5 epochs, batch size 32, Adam, binary cross-entropy)
- LSTM: Embedding(5000, 64), SpatialDropout1D, LSTM(64, dropout 0.2, recurrent dropout 0.2), Dense(1, sigmoid).
- ANN: Dense(16, ReLU), Dropout(0.2), Dense(8, ReLU), Dense(1, sigmoid).
- Hybrid: the average of both outputs, thresholded at 0.5.

## Results

Held-out test set of 180,071 URLs (confusion matrices from `Figure_1.png` and `Figure_3.png`):

| Model | Accuracy | Phishing missed (FN) | Legitimate flagged (FP) |
|---|---|---|---|
| LSTM | 99.86% | 180 | 79 |
| Hybrid LSTM + ANN | 98.51% | 2,681 | 0 |

The hybrid never flags a legitimate URL, but it misses more phishing URLs than the LSTM alone. The ANN only sees four features, so it drags the average down. Next steps are in the last section.

## Streamlit app (`app.py`)

- Register and log in (SQLite).
- Choose LSTM, ANN, or Hybrid, enter a URL, and get a Phishing or Legitimate result with safety tips.
- Run it with `streamlit run app.py`.

## Setup

```bash
pip install -r requirements.txt
python train2.py        # builds MiniHDFS, trains both models, saves them
streamlit run app.py
```

The dataset is not included because of its size. Put your CSV in the project folder as `URL_dataset.csv`, with columns `url` and `type` (`phishing` / `legitimate`).

## Limitations

- Login is demo-level: passwords are not hashed yet. Do not reuse a real password.
- MiniHDFS is a simulation. It shows block storage and replication on one machine, not a real cluster.
- Only four URL features feed the ANN.

## Possible improvements

- Hash passwords (bcrypt) before storing them.
- Add features such as suspicious keywords, IP-based hosts, and subdomain count.
- Weight the hybrid average instead of using a plain mean, or try a bidirectional LSTM.
- Move MiniHDFS to a real Hadoop setup.

## Author

Aditya R Kulkarni
