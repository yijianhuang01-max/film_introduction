# Small Dataset Feature - Implementation Summary

## Overview

Added a new `small_dataset` feature to help beginners start quickly by training models on only 1% of the data, significantly reducing training time.

## Changes Made

### 1. Configuration Files

**train_policy.json**

- Added `small_dataset` parameter (boolean, default: false)
- When set to true, only the first 1% of cleaned dataset is used for training
- Minimum 100 samples guaranteed

### 2. Backend Code

**train.py**

- Updated `get_model_filename()` to add `_small_dataset` suffix when applicable
- Modified `train_model()` to:
  - Read `small_dataset` parameter from policy
  - Slice data to 1% if enabled (minimum 100 samples)
  - Pass flag to filename generator
  - Display notification in training output

**test.py**

- Updated `get_model_path()` to handle `_small_dataset` suffix
- Modified `test_model()` to:
  - Accept `use_small_dataset` parameter
  - Try fallback to full dataset model if small dataset model not found
  - Display appropriate warnings

**backend_api.py**

- Updated `/api/predict` endpoint to accept `use_small_dataset` parameter
- Pass parameter to `test_model()` function

### 3. Frontend Code

**TrainModelPage.jsx**

- Added `useSmallDataset` state variable
- Added checkbox UI element with description
- Pass `small_dataset` flag in training policy to backend
- Display notification in training log when enabled

**FindMoviesPage.jsx**

- Added `useSmallDataset` state variable
- Added checkbox UI element with description
- Pass `use_small_dataset` flag to backend API

### 4. Documentation

**QUICKSTART.md**

- Added "Quick Test (For Beginners)" section highlighting small dataset mode
- Updated all training examples to mention small dataset option
- Added tips about small dataset models
- Updated troubleshooting section

**README.md**

- Added `small_dataset` parameter to training policy documentation
- Updated notes section with small dataset information
- Updated troubleshooting section
- Added model naming convention for small dataset models

## Model Naming Convention

Models trained with small dataset are saved with `_small_dataset` suffix:

- Full dataset: `MF_50.pkl`, `RNN_128_2.pth`
- Small dataset: `MF_50_small_dataset.pkl`, `RNN_128_2_small_dataset.pth`

## Usage Examples

### Command Line

```bash
# Edit train_policy.json
{
  "small_dataset": true
}

# Train model
python train.py MF
```

### Web Interface

1. Go to "Train your model" page
2. Check "Use small dataset (1% of data)" checkbox
3. Click "Start Training"

### Testing

```bash
# For small dataset models, no changes needed
# test.py will automatically find the correct model
python test.py MF
```

Or in web interface:

1. Go to "Find the movies you like" page
2. Check "Use small dataset model" if you trained with small dataset
3. Get recommendations

## Technical Details

- Minimum sample size: 100 (to ensure meaningful training)
- Data selection: First 1% of cleaned dataset (after preprocessing)
- Backward compatible: Existing code works without changes
- Automatic fallback: If small dataset model not found, tries full dataset model
