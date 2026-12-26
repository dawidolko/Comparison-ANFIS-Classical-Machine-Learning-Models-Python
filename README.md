<p align="center">
  <a href="https://github.com/dawidolko/Comparison-ANFIS-Classical-Machine-Learning-Models-Python"><img src="docs/readme/banner.webp" alt="ANFIS vs Classical ML banner: Gaussian membership functions learned for six wine features" width="100%"></a>
</p>

<p align="center">
  <img src="docs/assets/logo.svg" width="96" alt="ANFIS vs Classical Machine Learning logo">
</p>

# ANFIS vs Classical Machine Learning

> 🚀 **ANFIS vs Classical Machine Learning** - Comprehensive comparison of Adaptive Neuro-Fuzzy Inference System with traditional ML algorithms on real-world datasets

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.20-FF6F00?logo=tensorflow&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.5%2B-F7931E?logo=scikitlearn&logoColor=white)
![pandas](https://img.shields.io/badge/pandas-2.2%2B-150458?logo=pandas&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-app-FF4B4B?logo=streamlit&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-green)

**Video:** [Watch the demo on YouTube](https://youtu.be/O3X3MsWPVi8)

## 📋 Description

Welcome to the **ANFIS vs Classical Machine Learning** repository! This comprehensive project compares ANFIS (Adaptive Neuro-Fuzzy Inference System) with classical machine learning algorithms on two real-world datasets: Wine Quality Classification and Concrete Compressive Strength Prediction. The system demonstrates the power of neuro-fuzzy systems by combining the learning capabilities of neural networks with the interpretability of fuzzy logic systems.

Built with TensorFlow/Keras and featuring automated pipeline execution, this project showcases best practices in fuzzy systems implementation, machine learning model comparison, and scientific experimentation. The system includes comprehensive data exploration, cross-validation, membership function visualization, and an interactive Streamlit GUI for browsing the results, the learned rules and the data.

## 📁 Repository Structure

```
Comparison-ANFIS-Classical-Machine-Learning-Models-Python/
├── 📁 data/                              # Datasets (part of the repository)
│   ├── 📁 wine-quality/
│   │   ├── 🍷 winequality-red.csv        # Red wine dataset
│   │   └── 🍷 winequality-white.csv      # White wine dataset
│   ├── 📁 concrete-strength/
│   │   └── 🏗️ Concrete_Data.csv          # Concrete strength dataset
│   ├── winequality.names                 # Description of the wine dataset
│   └── datasets_summary.json             # Row counts of every split
├── 📁 models/                            # Trained models (generated, not in git)
│   ├── anfis_{dataset}_best_{n}memb.weights.h5
│   ├── nn_*.keras                        # Neural networks
│   ├── svm_*.pkl                         # SVM models
│   └── rf_*.pkl                          # Random Forest models
├── 📁 results/                           # Generated plots and metrics (not in git)
│   ├── 📊 model_comparison_bar_{wine,concrete}.png
│   ├── 📈 overfitting_analysis_{wine,concrete}.png
│   ├── 🧠 anfis_{dataset}_{n}memb_training.png
│   ├── 📉 membership_functions_{dataset}_{n}memb.png
│   ├── 📊 wine_class_distribution.png
│   ├── 🔥 wine_correlation.png, concrete_correlation.png
│   └── *.json                            # Numerical results, rules, cross-validation
├── 📁 docs/                              # Theory notes and project documentation (Polish)
├── 📁 .tools/docker/                     # Dockerfile and Compose file for the GUI
├── 🧠 anfis.py                           # ANFIS core implementation
├── 📊 data_exploration.py                # Exploratory data analysis
├── 🔄 data_preprocessing.py              # Data preparation and normalization
├── 🏋️ train_anfis.py                     # ANFIS model training and cross-validation
├── 🤖 train_comparison_models.py         # Train NN, SVM, Random Forest
├── 📈 compare_all_models.py              # Results comparison and visualization
├── 📉 visualize_membership_functions.py  # Membership function plots
├── 🛠️ utils.py                           # Helper functions (since v1.1.0)
├── 📐 scaller.py                         # Scaler management (since v1.1.0)
├── 🔍 view_npy.py                        # Preview of the saved .npy arrays
├── 🎯 app.py                             # Streamlit web interface
├── 🚀 main.py                            # Main automated pipeline
├── 📋 requirements.txt                   # Python dependencies
├── 🔧 setup.sh                           # Linux/macOS setup script
├── 🔧 setup.bat                          # Windows setup script
├── 🔧 monitor.sh                         # Helper script for watching the training
├── 📖 MANUAL_INSTRUCTION.md              # Detailed installation guide
└── 📖 README.md                          # Project documentation
```

`{dataset}` is `all`, `red`, `white` or `concrete`; `{n}` is the number of membership functions, 2 or 3.

### Main Modules

- **`anfis.py`**
  - `ANFISModel` - the complete model for classification and regression, with `fit()`, `update_weights()`, `get_membership_functions()` and `to_rules_json()`
  - `FuzzyLayer`, `RuleLayer`, `NormLayer`, `DefuzzLayer`, `SummationLayer` - the five layers of the network, written as Keras layers
- **`train_anfis.py`** - training, learning curves, diagnostics on the training set, rule extraction to JSON and 5-fold cross-validation
- **`utils.py`** - `load_anfis_model()` loads a model from saved weights, `load_results()` collects the saved metrics
- **`scaller.py`** - `load_scalers()`, `get_scaler_11d()` and `get_scaler_12d()` load the saved scalers

## 🚀 Quick Start

### Prerequisites

- **Python** 3.10 or newer
- **pip** package manager
- **4GB RAM** minimum
- **~1GB disk space** for dependencies and datasets

### Clone the Repository

```bash
git clone https://github.com/dawidolko/Comparison-ANFIS-Classical-Machine-Learning-Models-Python.git
cd Comparison-ANFIS-Classical-Machine-Learning-Models-Python
```

### One-Command Automated Setup

#### Linux/macOS:

```bash
chmod +x setup.sh
./setup.sh
```

#### Windows:

```bat
setup.bat
```

### What the Setup Script Does:

1. ✅ Creates virtual environment
2. ✅ Installs all dependencies
3. ✅ Preprocesses the datasets (the CSV files are in the repository)
4. ✅ Trains ANFIS models (2 & 3 membership functions)
5. ✅ Performs 5-fold cross-validation
6. ✅ Visualizes membership functions
7. ✅ Generates data exploration plots
8. ✅ Trains comparison models (NN, SVM, RF)
9. ✅ Creates comparison charts
10. ✅ Launches Streamlit GUI at [http://localhost:8501](http://localhost:8501)

**⏱️ Estimated time:** 15-30 minutes (CPU-dependent)

## ⚙️ System Requirements

### **Essential Tools:**

- **Python** 3.10 or newer (the pinned TensorFlow 2.20 also runs on Python 3.13)
- **pip** package manager
- **4GB RAM** minimum (8GB recommended)
- **1GB disk space** for dependencies

### **Required Python Libraries:**

```
tensorflow==2.20.0
numpy>=2.0.0
pandas>=2.2.0
scikit-learn>=1.5.0
matplotlib>=3.9.0
seaborn>=0.13.0
streamlit>=1.39.0
Pillow>=10
```

### **Manual Installation:**

```bash
# Install dependencies
pip install -r requirements.txt

# Run automated pipeline
python main.py

# Or run individual steps (see the Step-by-Step Manual Execution section)
```

`main.py` runs exploration, preprocessing, ANFIS training, the comparison models, the membership function plots and the final comparison, one after another.

### **Development Environment:**

- **Code Editor** (VS Code, PyCharm, Jupyter Notebook)
- **Python Debugger** for development
- **Git** for version control

## ✨ Key Features

### **🧠 ANFIS Implementation**

- **5-Layer Takagi-Sugeno-Kang Architecture:**
  1. **Fuzzy Layer** - Gaussian membership functions with learned parameters
  2. **Rule Layer** - Fuzzy rule generation (T-norm multiplication)
  3. **Norm Layer** - Rule weight normalization
  4. **Defuzz Layer** - TSK-type defuzzification with linear consequents
  5. **Summation Layer** - Weighted output aggregation

- **Configurable Membership Functions:**
  - 2 membership functions: 2,048 fuzzy rules for wine (2¹¹), 256 for concrete (2⁸)
  - 3 membership functions: 177,147 fuzzy rules for wine (3¹¹), 6,561 for concrete (3⁸)

- **Advanced Training:**
  - Nadam optimizer (learning rate: 0.001)
  - Early stopping (patience: 10 epochs)
  - Model checkpointing (saves best weights)
  - 20 training epochs, batch size 32
  - Loss: binary cross-entropy (classification), mean squared error (regression)

### **📊 Two Real-World Datasets**

#### **1. Wine Quality Classification 🍷**

- **Source:** [UCI Machine Learning Repository](https://archive.ics.uci.edu/ml/datasets/wine+quality)
- **Samples:** 6,497 (1,599 red + 4,898 white wines)
- **Features:** 11 physicochemical properties
  - Fixed acidity, volatile acidity, citric acid
  - Residual sugar, chlorides
  - Free/total sulfur dioxide
  - Density, pH, sulphates, alcohol
- **Task:** Binary classification (quality > 5 vs ≤ 5)
- **Variants:** Combined (all), red only, white only

#### **2. Concrete Compressive Strength 🏗️**

- **Source:** [UCI Machine Learning Repository](https://archive.ics.uci.edu/ml/datasets/Concrete+Compressive+Strength)
- **Samples:** 1,030
- **Features:** 8 concrete components
  - Cement, blast furnace slag, fly ash
  - Water, superplasticizer
  - Coarse/fine aggregate, age (days)
- **Task:** Regression (predict compressive strength in MPa)

### **🤖 Model Comparison**

| Model              | Type           | Configuration                       |
| ------------------ | -------------- | ----------------------------------- |
| **ANFIS**          | Neuro-Fuzzy    | 2 & 3 Gaussian membership functions |
| **Neural Network** | Deep Learning  | Wine: 32→Dropout→16→Dropout→1, concrete: 64→32→1 |
| **SVM**            | Kernel Methods | RBF kernel, C=1.0 (wine), C=100 (concrete) |
| **Random Forest**  | Ensemble       | 100 trees, no depth limit |

### **📈 Comprehensive Evaluation**

- **Cross-Validation:** 5-fold stratified (classification) / standard (regression)
- **Metrics:** Accuracy, MAE, MSE, train-test gap
- **Overfitting Analysis:** Train-test performance comparison
- **Reproducibility:** One fixed random seed (42) and one 80/20 split for every model

### **📊 Rich Visualizations**

- Training curves (accuracy/loss over epochs)
- Prediction scatter plots (predicted vs actual)
- Membership function plots for top features
- Correlation heatmaps
- Feature distribution histograms
- Model comparison bar charts
- Overfitting analysis plots
- Publication-ready 300 DPI PNG exports

### **🎯 Interactive GUI**

Streamlit web interface with:

- 🏠 **Home** - Project overview, both problems and the ANFIS architecture
- 📊 **ANFIS Results** - Metrics, learning curves, diagnostics, membership functions and cross-validation of each trained model
- 📜 **Rules and History** - The extracted fuzzy rules (with a JSON download) and the training history
- 🆚 **Model Comparison** - ANFIS vs Neural Network vs SVM vs Random Forest
- 📈 **Data Analysis** - Dataset insights and distributions

The interface is in Polish.

![Home page of the Streamlit app with both problems and the ANFIS architecture](docs/readme/app-home.webp)

![Model comparison page of the Streamlit app with train and test accuracy of the five wine models](docs/readme/app-comparison.webp)

_Bars from left to right: ANFIS (2 MF), ANFIS (3 MF), Neural Network, SVM, Random Forest._

### **🔧 Modular Architecture**

- Separate modules for each functionality
- Clean separation of concerns (v1.1.0)
- Reusable utility functions
- Easy to extend and modify
- Well-documented code with docstrings

## 🛠️ Technologies Used

- **TensorFlow 2.20** - Deep learning framework
- **Keras** - High-level neural networks API
- **NumPy** - Numerical computing
- **Pandas** - Data manipulation and analysis
- **Scikit-learn** - Machine learning algorithms
- **Matplotlib** - Data visualization
- **Seaborn** - Statistical data visualization
- **Streamlit** - Interactive web applications
- **Pillow** - Loading the generated plots in the web interface
- **HDF5** - File format of the saved ANFIS weights

## 📖 Step-by-Step Manual Execution

### Step 1: Data Exploration 📊

```bash
python data_exploration.py
```

**What it does:**

- Loads the Wine Quality dataset (red + white) and the Concrete dataset from `data/`
- Combines the wine datasets (6,497 samples total)
- Analyzes quality distribution (scale 3-9)
- Checks for missing values and feature correlations
- Generates visualizations

**Output:**

- ✅ `wine_class_distribution.png` - Quality distribution histogram
- ✅ `wine_correlation.png` - Feature correlation heatmap
- ✅ `wine_feature_distributions.png`, `wine_pairplot.png` - Feature distributions and pair plot
- ✅ `concrete_target_distribution.png`, `concrete_correlation.png`, `concrete_feature_distributions.png`, `concrete_pairplot.png` - The same for concrete

![Histogram of the wine quality scores and the two classes, 2,384 low and 4,113 high](docs/readme/wine-classes.webp)

![Correlation matrix of the wine features](docs/readme/wine-correlation.webp)

### Step 2: Data Preprocessing 🔄

```bash
python data_preprocessing.py
```

**What it does:**

- Transforms problem into binary classification:
  - **Class 0** (poor quality): quality ≤ 5
  - **Class 1** (good quality): quality > 5
- Uses the 11 physicochemical features
- Splits data: 80% training, 20% testing
- Applies StandardScaler normalization (critical for ANFIS!)
- Saves processed data to `.npy` files
- Prepares all wines, red only, white only and concrete as separate sets

**Output (all wines):**

- ✅ 5,197 training samples
- ✅ 1,300 test samples
- ✅ Class distribution: 2,384 poor / 4,113 good quality

### Step 3: ANFIS Training 🧠

```bash
python train_anfis.py
```

**What it does:**

- Trains 2 ANFIS models per dataset (by default for all wines):
  - **ANFIS with 2 membership functions** (2,048 rules)
  - **ANFIS with 3 membership functions** (177,147 rules)
- Each model trains for 20 epochs
- Uses Nadam optimizer + binary cross-entropy
- Saves best model weights (ModelCheckpoint)
- Early stopping after 10 epochs without improvement
- Generates training plots for each model
- Extracts the fuzzy rules to `anfis_{dataset}_{n}memb_rules.json`

**Options:**

```bash
# All datasets, 2 and 3 membership functions, with 5-fold cross-validation
python train_anfis.py --datasets concrete all red white --memb 2 3 --epochs 20 --cv
```

**ANFIS Architecture:**

1. **FuzzyLayer** - Gaussian membership functions (μ(x) = exp(-(x-c)²/(2σ²)))
2. **RuleLayer** - Fuzzy rule generation (T-norm AND operation)
3. **NormLayer** - Rule weight normalization
4. **DefuzzLayer** - TSK defuzzification (linear combination)
5. **SummationLayer** - Output aggregation

**Results:**

- ✅ ANFIS (2 functions): Test Accuracy = **69.06%**
- ✅ ANFIS (3 functions): Test Accuracy = **76.48%**
- ✅ Models saved in `models/`
- ✅ Training plots in `results/`
- ✅ 5-fold cross-validation, ANFIS (3 functions): **76.34% ± 0.89%**

![Accuracy and loss of ANFIS with 2 membership functions during training on all wines](docs/readme/anfis-training.webp)

**Execution time:** ~2 minutes for the default models, longer with all datasets and `--cv`

### Step 4: Comparison Models Training 🤖

```bash
python train_comparison_models.py
```

**What it does:**
Trains 3 classical machine learning models, for wine (classification) and for concrete (regression):

#### **Neural Network (NN)**

- Wine: 32 → Dropout(0.3) → 16 → Dropout(0.2) → 1
- Concrete: 64 → 32 → 1
- Activation functions: ReLU + Sigmoid (wine), ReLU + linear output (concrete)
- Optimizer: Adam
- 50 epochs (wine), 100 epochs (concrete)

#### **Support Vector Machine (SVM)**

- Kernel: RBF (Radial Basis Function)
- Hyperparameters: C=1.0, gamma='scale' (wine), C=100 (concrete)
- Scaling inside the pipeline: `make_pipeline(StandardScaler(), ...)`

#### **Random Forest**

- 100 decision trees, no depth limit
- Balanced class weights (wine)
- Parallel training (n_jobs=-1)

**Results (all wines):**

- ✅ Neural Network: Test Accuracy = **75.69%**
- ✅ SVM: Test Accuracy = **77.85%**
- ✅ Random Forest: Test Accuracy = **83.23%** 🏆
- ✅ All models saved in `models/`

**Execution time:** ~5-10 minutes

### Step 5: Model Comparison 📈

```bash
python compare_all_models.py
```

**What it does:**

- Loads results from all 5 models
- Generates 2 comparison plots for each problem (`wine` and `concrete`):
  - **model_comparison_bar_{wine,concrete}.png** - Train vs Test bar chart
  - **overfitting_analysis_{wine,concrete}.png** - Train-Test gap analysis

**Final Rankings:**

```
🥇 #1: Random Forest     - 83.23% (overfitting: 14.46% ⚠️)
🥈 #2: SVM               - 77.85% (minimal overfitting: 1.47%)
🥉 #3: ANFIS (3 functions)- 76.48% (slight overfitting: 4.59%)
   #4: Neural Network    - 75.69% (minimal overfitting: 1.76%)
   #5: ANFIS (2 functions)- 69.06% (no overfitting: 0.75%)
```

### Step 6: Membership Function Visualization 📉

```bash
python visualize_membership_functions.py
```

**What it does:**

- Loads ANFIS model weights (choose them with `--datasets` and `--memb`)
- Plots Gaussian membership functions for 6 most important features
- Saves visualizations to `membership_functions_{dataset}_{n}memb.png`

![Gaussian membership functions learned by ANFIS for six wine features, three functions per feature](docs/readme/membership-wine.webp)

![Gaussian membership functions learned by ANFIS for six concrete features, two functions per feature](docs/readme/membership-concrete.webp)

### Step 7: Launch Interactive GUI 🎯

```bash
streamlit run app.py
```

**Features:**

- Results, rules and training history of every ANFIS model
- Model comparison dashboard
- ANFIS architecture explanations
- Data exploration tools
- Browsable plots for both datasets

Access at: [http://localhost:8501](http://localhost:8501)

The GUI also runs in Docker:

```bash
cd .tools/docker
docker compose up --build
```

## 📊 Results Analysis

### Final Model Comparison

#### Wine Quality (all wines, accuracy)

| Ranking | Model          | Test Accuracy | Train Accuracy | Overfitting | Interpretability    |
| ------- | -------------- | ------------- | -------------- | ----------- | ------------------- |
| 🥇      | Random Forest  | **83.23%**    | 97.69%         | 14.46% ⚠️   | ❌ Black box        |
| 🥈      | SVM            | **77.85%**    | 79.31%         | 1.47% ✅    | ❌ Black box        |
| 🥉      | ANFIS (3 MF)   | **76.48%**    | 81.08%         | 4.59% ✅    | ✅ **Fuzzy rules!** |
| 4       | Neural Network | **75.69%**    | 77.45%         | 1.76% ✅    | ❌ Black box        |
| 5       | ANFIS (2 MF)   | **69.06%**    | 69.81%         | 0.75% ✅    | ✅ **Fuzzy rules!** |

The figures come from the run described in the project documentation. A new run can differ by a few points, because the model settings and the library versions have changed since (a later run gave ANFIS with 2 functions 75.1% and ANFIS with 3 functions 77.0%).

#### Concrete Strength (mean absolute error in MPa, lower is better)

| Ranking | Model          | Test MAE | Train MAE | Gap  |
| ------- | -------------- | -------- | --------- | ---- |
| 🥇      | Random Forest  | **4.67** | 2.31      | 2.36 |
| 🥈      | ANFIS (3 MF)   | **5.18** | 4.23      | 0.95 |
| 🥉      | Neural Network | **5.92** | 4.87      | 1.05 |
| 4       | SVM            | **6.12** | 5.34      | 0.78 |
| 5       | ANFIS (2 MF)   | **6.89** | 6.45      | 0.44 |

### Key Insights

✅ **ANFIS is Competitive!**

- ANFIS (3 functions) achieves 76.48% - only 6.75% below best model
- Better than classical Neural Network (75.69%)
- Minimal overfitting (4.59%)

✅ **ANFIS Provides Interpretability!**

- Visualized membership functions show learned patterns
- Identifiable fuzzy rules (e.g., "IF alcohol HIGH AND acidity LOW THEN quality GOOD")
- Other models are "black boxes"

⚠️ **Random Forest Overfits**

- Highest test accuracy (83.23%)
- But the largest overfitting (14.46%)
- Train accuracy = 97.69% (nearly perfect fit to training data)

🔬 **3 Membership Functions >> 2 Membership Functions**

- +7.42% accuracy improvement (76.48% vs 69.06%)
- More rules = better data representation
- Computational trade-off: 2,048 rules vs 177,147 rules

## 🔬 Fuzzy Logic Elements in ANFIS

### Gaussian Membership Function

```
μ(x) = exp(-(x - c)² / (2σ²))
```

**Parameters (learned during training):**

- `c` - center of function
- `σ` - width/spread of function

### Fuzzy Rules Example

```
Rule 1: IF alcohol is HIGH AND acidity is LOW
        THEN quality is GOOD

Rule 2: IF alcohol is LOW AND acidity is HIGH
        THEN quality is POOR
```

### Takagi-Sugeno Defuzzification

```
Output = Σ(wᵢ × (aᵢx₁ + bᵢx₂ + ... + cᵢ))
```

where `wᵢ` are normalized rule weights

### Rule Extraction

After training, the centers and widths of the membership functions and the consequents of the rules are read from the network and saved as JSON (`results/anfis_{dataset}_{n}memb_rules.json`), so a rule can be read as "IF ... THEN ...". The GUI shows them on the Rules and History page.

## 🔧 Technical Details

- **Normalization:** StandardScaler
- **Split:** 80% training, 20% testing, seed 42
- **Optimizer:** Nadam, learning rate 0.001
- **Training:** 20 epochs, batch size 32, early stopping with patience 10
- **Loss:** binary cross-entropy for wine, mean squared error for concrete
- **Cross-validation:** 5 folds, 10 epochs per fold, stratified for wine, standard for concrete

## 🆕 Version 1.1.0 Changes

### ✅ Optimizations Implemented

1. **🖼️ Fixed Matplotlib Blocking**
   - Added `matplotlib.use('Agg')` to the exploration, comparison and membership function scripts
   - Removed all `plt.show()` calls - plots save automatically
   - **Effect:** Pipeline executes without stopping for windows!

2. **📦 Business Logic Separation**
   - Created `utils.py` - ANFIS model and results loading functions
   - Created `scaller.py` - centralized scaler management
   - **Effect:** `app.py` contains only Streamlit UI code

3. **🚫 Extended .gitignore**
   - Ignores generated files (`*.npy`, `*.h5`, `*.pkl`, `*.png`)
   - **Effect:** Repository clean of binary artifacts

4. **📚 Complete Documentation**
   - `MANUAL_INSTRUCTION.md` - step-by-step installation guide
   - **Backward compatible:** All changes maintain compatibility ✅

## 🧰 Troubleshooting

### Issue: Streamlit doesn't launch automatically

**Solution:** Manually run `streamlit run app.py` after setup completes

### Issue: TensorFlow installation fails

**Solution:**

- Ensure Python 3.10 or newer, 64-bit
- Try: `pip install tensorflow==2.20.0 --no-cache-dir`

### Issue: Out of memory during training

**Solution:** Reduce the batch size: `python train_anfis.py --batch-size 16`

### Issue: Matplotlib backend errors

**Solution:**

- Install: `sudo apt install python3-tk` (Debian/Ubuntu)
- Or use backend: `export MPLBACKEND=Agg` before running scripts

### Issue: Dataset files are missing

**Solution:** The CSV files are part of the repository. Restore them with `git checkout -- data`, or download the datasets from the UCI ML Repository and place them in `data/wine-quality/` and `data/concrete-strength/`

## 🎓 Conclusions

1. **ANFIS combines best of both worlds:**
   - Learning like neural networks
   - Interpretation like expert systems

2. **3 membership functions significantly better than 2:**
   - +7.42% accuracy (76.48% vs 69.06%)
   - More rules = better data representation

3. **ANFIS vs Classical Models:**
   - Random Forest best but overfits
   - SVM solid choice (77.85%, minimal overfitting)
   - **ANFIS excellent compromise:** good accuracy + interpretability

4. **Wine Quality Problem:**
   - 11 numerical features, 6,497 samples
   - Class imbalance (37% poor / 63% good quality)
   - All models except ANFIS with 2 functions achieve >75% accuracy

## 📚 References

1. **ANFIS:** J.-S. R. Jang, "ANFIS: adaptive-network-based fuzzy inference system," IEEE Transactions on Systems, Man, and Cybernetics, vol. 23, no. 3, pp. 665-685, 1993.
2. **Wine Quality Dataset:** P. Cortez et al., "Modeling wine preferences by data mining from physicochemical properties," Decision Support Systems, 2009.
3. **Concrete Dataset:** I-C. Yeh, "Modeling of strength of high-performance concrete using artificial neural networks," Cement and Concrete Research, 1998.
4. **Base implementation:** [Gregor Lenhard, ANFIS TensorFlow 2.0](https://github.com/gregorLen/AnfisTensorflow2.0)

## 🎬 Demo

[![Video demo of the ANFIS comparison project on YouTube](https://img.youtube.com/vi/O3X3MsWPVi8/hqdefault.jpg)](https://youtu.be/O3X3MsWPVi8)

## 🤝 Contributing

Contributions are highly welcomed! Here's how you can help:

- 🐛 **Report bugs** - Found an issue? Let us know!
- 💡 **Suggest improvements** - Have ideas for better features?
- 🔧 **Submit pull requests** - Share your enhancements and solutions
- 📖 **Improve documentation** - Help make the project clearer

Feel free to open issues or reach out through GitHub for any questions or suggestions.

## 👨‍💻 Authors

Created by:

- **Dawid Olko** - Project Lead
- **Piotr Smoła** - ML Implementation
- **Jakub Opar** - Data Analysis
- **Michał Pilecki** - Visualization

Course: Fuzzy Systems  
Supervisor: mgr inż. Marcin Mrukowicz  
Rzeszów, 2025/2026

## ❤️ Support

Like the project? You can support it with [GitHub Sponsors](https://github.com/sponsors/dawidolko) or [Buy Coffee](https://buycoffee.to/dawidolko).

## 📄 License

This project is open source and available under the [MIT License](LICENSE).
