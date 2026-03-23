# Movie Recommendation System

A comprehensive movie recommendation system implementing multiple algorithms including Matrix Factorization, RNN, LSTM, SASRec, and BERT4Rec models, with a React-based web interface.

## Project Structure

```
film_introduction_system/
├── datasets/                    # Raw datasets (MovieLens)
│   ├── movies.csv
│   ├── ratings.csv
│   ├── tags.csv
│   └── dataset_info.txt
├── dataset_cleaned/             # Cleaned datasets for each model
├── data_preprocessing/          # Data preprocessing scripts
│   ├── mf_preprocessing.py
│   ├── rnn_preprocessing.py
│   ├── lstm_preprocessing.py
│   └── transformer_preprocessing.py
├── model_backbones/             # Model implementations
│   ├── mf_backbone.py
│   ├── rnn_backbone.py
│   ├── lstm_backbone.py
│   └── transformer_backbone.py
├── utils/                       # Utility functions
│   ├── data_loader.py
│   ├── metrics.py
│   └── __init__.py
├── models/                      # Trained models
├── frontend/                    # React frontend
│   ├── src/
│   │   ├── pages/
│   │   ├── App.jsx
│   │   └── main.jsx
│   ├── package.json
│   └── vite.config.js
├── model_config.json            # Model hyperparameters
├── train_policy.json            # Training parameters
├── train.py                     # Training script
├── test.py                      # Testing script
├── user_input.py                # User input for testing
├── backend_api.py               # Flask backend API
└── README.md
```

## Requirements

### Python Dependencies
```bash
pip install -r requirements.txt
```

`requirements.txt` is intentionally minimal and only lists the top-level Python packages used by the project.

### CUDA PyTorch Note

If you want GPU training or inference, install a CUDA-enabled PyTorch build separately instead of relying on the default `torch` package resolution.

Typical workflow:

```bash
pip install -r requirements.txt
pip uninstall -y torch
pip install torch --index-url https://download.pytorch.org/whl/cu126
```

Adjust the CUDA wheel index to match your server's CUDA runtime and the PyTorch version you want to use. If you install the CPU-only wheel, the project will run, but training will not use the GPU.

### Frontend Dependencies
```bash
cd frontend
npm install
```

## Usage

### 1. Direct Training (Command Line)

Train a model directly from the command line:

```bash
# Train Matrix Factorization model
python train.py MF

# Train RNN model
python train.py RNN

# Train LSTM model
python train.py LSTM

# Train SASRec model
python train.py SASRec
```

The script will:
- Check if cleaned dataset exists
- Run preprocessing if needed
- Train the model
- Save the trained model to `models/` folder
- Print test results

### 2. Direct Testing (Command Line)

Test a trained model:

```bash
# First, edit user_input.py to set your preferences
# Then run:
python test.py MF
```

### 3. Web Interface

#### Start Backend Server
```bash
python backend_api.py
```
The backend will run on `http://localhost:5000`

#### Start Frontend
```bash
cd frontend
npm run dev
```
The frontend will run on `http://localhost:3000`

#### Using the Web Interface

**Page 1: Find the movies you like**
- Input your movie ratings (either via file or manual entry)
- Select a model (MF, RNN, LSTM, SASRec, or BERT4Rec)
- Optionally customize model parameters
- Check "Use small dataset model" if you trained with small dataset
- Click "Upload & Get Recommendations"
- View recommended movies

**Page 2: Train your model**
- Select a model to train
- Optionally customize model hyperparameters
- Optionally customize training policy
- **Check "Use small dataset (1% of data)"** for quick training (recommended for beginners)
- Click "Start Training"
- Monitor training progress in the log

## Configuration

### Model Configuration (model_config.json)

Defines hyperparameters for each model:

- **MF**: `latent_dim`
- **RNN**: `hidden_size`, `num_layers`, `embedding_dim`, `dropout`
- **LSTM**: `hidden_size`, `num_layers`, `embedding_dim`, `dropout`
- **SASRec/BERT4Rec**: `embedding_dim`, `num_heads`, `num_layers`, `dropout`, `max_seq_length`

### Training Policy (train_policy.json)

Defines general training parameters:

- `train_test_split_ratio`: Train/test split ratio
- `batch_size`: Batch size for neural networks
- `epochs`: Number of training epochs
- `learning_rate`: Learning rate
- `optimizer`: Optimizer type (adam, sgd, rmsprop)
- `weight_decay`: L2 regularization
- `early_stopping_patience`: Early stopping patience
- `mf_iterations`: Iterations for MF
- `mf_learning_rate`: Learning rate for MF
- `mf_regularization`: Regularization for MF
- **`small_dataset`**: If true, use only 1% of data for quick training (recommended for beginners)

## Models

### Matrix Factorization (MF)
Classical collaborative filtering approach using matrix factorization with gradient descent.

### RNN
Recurrent Neural Network for sequential recommendation based on user's viewing history.

### LSTM
Long Short-Term Memory network for capturing long-term dependencies in user behavior.

### SASRec and BERT4Rec
Sequential self-attention models for recommendation. The attention backbone is frozen during training and only the embedding/output layers are fine-tuned to reduce training time.

## Dataset

The system uses the MovieLens 32M dataset containing:
- 87,585 movies
- 32,000,204 ratings
- 2,000,072 tags

## Notes

- **Small Dataset Mode**: Set `"small_dataset": true` in `train_policy.json` to train on only 1% of data for quick testing
- Models trained with small dataset are saved with `_small_dataset` suffix (e.g., `MF_50_small_dataset.pkl`)
- First training run will preprocess the data (may take time for large datasets)
- Cleaned datasets are cached in `dataset_cleaned/` folder
- Trained models are saved in `models/` folder with naming convention: `{model_name}_{hyperparameters}`
- Neural network models require PyTorch
- The system automatically uses GPU if available, but only when your PyTorch installation includes CUDA support

## Troubleshooting

**Issue**: Model not found error when testing
**Solution**: Train the model first using `train.py`, or check if you need to enable/disable small_dataset mode

**Issue**: Dataset not found
**Solution**: Ensure CSV files are in the `datasets/` folder

**Issue**: Frontend can't connect to backend
**Solution**: Make sure backend_api.py is running on port 5000

**Issue**: Out of memory during training
**Solution**: Enable small dataset mode or reduce batch_size in train_policy.json

## License

This project is for educational purposes.
