# Quick Start Guide

## Installation

1. Install Python dependencies:
```bash
pip install -r requirements.txt
```

2. Install frontend dependencies:
```bash
cd frontend
npm install
cd ..
```

## Quick Test (For Beginners)

**NEW: Small Dataset Mode** - Train models with just 1% of the data for quick testing!

### Option 1: Command Line (Fastest)

1. Enable small dataset mode in `train_policy.json`:
```json
{
  "small_dataset": true
}
```

2. Train a simple Matrix Factorization model:
```bash
python train.py MF
```
This will train on only 1% of the data, making it much faster (1-2 minutes instead of 10+ minutes).

3. Test the model:
```bash
# Edit user_input.py first to set your movie preferences
python test.py MF
```

### Option 2: Web Interface (Recommended)

1. Start the backend server:
```bash
python backend_api.py
```

2. In a new terminal, start the frontend:
```bash
cd frontend
npm run dev
```

3. Open your browser and go to: `http://localhost:3000`

4. Use the web interface:
   - **Page 1 (Find movies)**: Get movie recommendations
   - **Page 2 (Train model)**: Train new models
     - **Check "Use small dataset"** for quick training (recommended for beginners)

## Example: Training Your First Model

### Using Command Line:
```bash
# With small dataset (1-2 minutes) - RECOMMENDED FOR BEGINNERS
# First, set "small_dataset": true in train_policy.json
python train.py MF

# With full dataset (5-10 minutes)
# Set "small_dataset": false in train_policy.json
python train.py MF

# Train RNN (slower, requires GPU recommended)
python train.py RNN
```
```

### Using Web Interface:
1. Go to "Train your model" page
2. Select "Matrix Factorization (MF)"
3. **Check "Use small dataset (1% of data)"** for quick training
4. Leave parameters empty (use defaults)
5. Click "Start Training"
6. Wait for training to complete (1-2 minutes with small dataset)
7. Check the log for results

## Example: Getting Recommendations

### Using Command Line:
1. Edit `user_input.py`:
```python
movie_ids = [1, 2, 3, 4, 5]  # Movies you've watched
ratings = [4.0, 3.5, 5.0, 2.0, 4.5]  # Your ratings
timestamps = [944249077, 944250228, 943230976, 944249077, 943228858]
num_predictions = 10  # Number of recommendations
```

2. Run:
```bash
python test.py MF
```

### Using Web Interface:
1. Go to "Find the movies you like" page
2. Enter movie IDs: `1, 2, 3, 4, 5`
3. Enter ratings: `4.0, 3.5, 5.0, 2.0, 4.5`
4. Select model: "Matrix Factorization (MF)"
5. **Check "Use small dataset model"** if you trained with small dataset
6. Set quantity: `10`
7. Click "Upload & Get Recommendations"

## Tips

- **For beginners**: Use small dataset mode (1% of data) for quick training and testing
- Small dataset models are saved with `_small_dataset` suffix (e.g., `MF_50_small_dataset.pkl`)
- Start with MF model (fastest to train)
- Neural network models (RNN, LSTM, SASRec, BERT4Rec) require more time and GPU is recommended
- First run will preprocess data (takes time, but cached for future runs)
- Check `models/` folder for saved models
- Check `dataset_cleaned/` folder for preprocessed data

## Troubleshooting

**"Model not found" error**: Train the model first
**"Dataset not found" error**: Ensure CSV files are in `datasets/` folder
**Frontend connection error**: Make sure backend is running on port 5000
**Out of memory**: Use small dataset mode or reduce batch_size in train_policy.json

## Next Steps

1. Try different models (RNN, LSTM, SASRec, BERT4Rec)
2. Customize hyperparameters in model_config.json
3. Adjust training policy in train_policy.json
4. Experiment with different movie inputs
5. Compare model performance
