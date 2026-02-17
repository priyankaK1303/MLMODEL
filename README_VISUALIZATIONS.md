# Recipe Recommendation System - Visualization Guide

## Overview
The `test2_optimized.py` script has been enhanced to automatically generate comprehensive visualization images that illustrate how the ML algorithms analyze and match recipes.

## What the Code Does

### Core Functionality
This is an **advanced recipe recommendation system** that uses multiple machine learning algorithms to match user input with recipes from a database. It then provides health-condition-specific recipe variants (e.g., for diabetes, heart disease, etc.).

### Key Components:

#### 1. **String Similarity Algorithms**
- **Levenshtein Distance**: Measures edit distance between strings
- **Jaro-Winkler Similarity**: Better for typos and short strings
- **N-gram Matching**: Compares character sequences
- **Subsequence Matching**: Finds longest common subsequences

#### 2. **TF-IDF Vectorization**
- Converts recipe names into numerical vectors using character-based n-grams (2-5 characters)
- Uses cosine similarity to measure how close the user input is to each recipe

#### 3. **Ensemble Scoring**
- Combines all algorithms with optimized weights:
  - Levenshtein: 25%
  - Jaro-Winkler: 30%
  - N-gram: 25%
  - Subsequence: 20%
- Final score = 40% TF-IDF + 60% Ensemble

#### 4. **Health Variant System**
- Retrieves condition-specific recipe modifications
- Falls back to default recipe if no specific variant exists

---

## Generated Images

When you run the program, it automatically creates **5 types of visualization images** in the `images/` folder:

### 1. **Score Breakdown** (`score_breakdown_<recipe>.png`)
- Bar chart showing individual metric scores
- Displays: Levenshtein, Jaro-Winkler, N-gram, and Subsequence scores
- Shows how each algorithm rated the match

### 2. **Score Comparison** (`score_comparison_<recipe>.png`)
- Compares TF-IDF, Ensemble, and Final scores
- Shows how the different scoring methods combine

### 3. **Top Matches** (`top_matches_<input>.png`)
- Horizontal bar chart of the top 5 recipe matches
- Helps visualize alternative recipe suggestions

### 4. **Metric Weights** (`metric_weights.png`)
- Pie chart showing the weight distribution in ensemble scoring
- Illustrates which algorithms have more influence

### 5. **Comprehensive Analysis** (`comprehensive_analysis_<recipe>.png`)
- 4-panel dashboard with all metrics in one view
- Includes: individual scores, comparison, weights, and contribution breakdown

---

## How to Use

### Prerequisites
Install required packages:
```bash
pip install numpy scikit-learn matplotlib
```

### Running the Program
```bash
python test2_optimized.py
```

### Workflow
1. **Enter a recipe name** (e.g., "biryani", "pasta", "cake")
2. The system analyzes using all algorithms
3. **Images are automatically generated** in the `images/` folder
4. Select a health condition/dietary preference
5. View the customized recipe

---

## Image Folder Structure
```
MLMODEL/
├── test2_optimized.py
├── recipes.json
└── images/
    ├── score_breakdown_<recipe_name>.png
    ├── score_comparison_<recipe_name>.png
    ├── top_matches_<user_input>.png
    ├── metric_weights.png
    └── comprehensive_analysis_<recipe_name>.png
```

---

## Example Output

When you search for "biryani", you'll get:
- `score_breakdown_chicken_biryani.png` - How each metric scored the match
- `score_comparison_chicken_biryani.png` - TF-IDF vs Ensemble vs Final
- `top_matches_biryani.png` - All biryani variants ranked
- `metric_weights.png` - Algorithm weight distribution
- `comprehensive_analysis_chicken_biryani.png` - Complete dashboard

---

## Technical Details

### Visualization Features
- **High Resolution**: All images saved at 300 DPI
- **Color-Coded**: Different colors for different metrics
- **Labeled Values**: Percentages displayed on charts
- **Professional Styling**: Bold fonts, grids, and proper spacing

### File Naming Convention
- Images are named based on the recipe key and user input
- Spaces in user input are replaced with underscores
- Recipe keys use the internal database naming

---

## Benefits of Visualizations

1. **Transparency**: See exactly how the AI makes decisions
2. **Debugging**: Identify which algorithms work best for different inputs
3. **Education**: Understand ML ensemble methods visually
4. **Reporting**: Use images in presentations or documentation
5. **Comparison**: Easily compare multiple recipe searches

---

## Modifications Made

### Added Imports
```python
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from pathlib import Path
import os
```

### Created Images Folder
```python
IMAGES_FOLDER = Path("images")
IMAGES_FOLDER.mkdir(exist_ok=True)
```

### Added 5 Visualization Functions
1. `plot_score_breakdown()` - Individual metric scores
2. `plot_score_comparison()` - Score type comparison
3. `plot_top_matches()` - Top recipe rankings
4. `plot_metric_weights_pie()` - Weight distribution
5. `plot_all_metrics_comparison()` - Comprehensive dashboard

### Modified Main Function
- Added visualization generation after recipe matching
- Calls all 5 plotting functions automatically
- Displays confirmation messages

---

## Future Enhancements

Potential additions:
- Time-series analysis of search patterns
- Heatmaps of ingredient similarities
- Network graphs of recipe relationships
- Interactive HTML dashboards
- Comparison across multiple searches

---

## Troubleshooting

**Issue**: Images not generating
- **Solution**: Ensure matplotlib is installed: `pip install matplotlib`

**Issue**: Permission error creating images folder
- **Solution**: Run from a directory where you have write permissions

**Issue**: Plots look distorted
- **Solution**: Update matplotlib: `pip install --upgrade matplotlib`

---

## Credits
- **ML Algorithms**: scikit-learn, custom implementations
- **Visualization**: matplotlib
- **Data Processing**: numpy, Python standard library
