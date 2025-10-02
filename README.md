# Tree-Based Models on Heart Disease Dataset

## 📌 Objective
Learn and apply **tree-based models** for classification (Decision Tree and Random Forest) on the **Heart Disease dataset**.

## 🛠 Tools Used
- Python
- Scikit-learn
- Pandas, Numpy
- Matplotlib
- Graphviz (for visualization)

## 📊 Steps Implemented
1. **Decision Tree Classifier**
   - Trained and evaluated using accuracy, confusion matrix, and classification report.
   - Visualized using Graphviz and exported as `decision_tree.pdf`.

2. **Overfitting Analysis**
   - Controlled `max_depth` and plotted train vs test accuracy to detect overfitting.

3. **Random Forest Classifier**
   - Trained a Random Forest model with 100 trees.
   - Compared accuracy with Decision Tree.

4. **Feature Importances**
   - Extracted and visualized feature importance using Random Forest.

5. **Cross-Validation**
   - Used Stratified 5-fold cross-validation for robust performance evaluation.

## 📈 Results
- Random Forest performed better than a single Decision Tree.
- Overfitting observed in deeper Decision Trees.
- Important features include chest pain type (`cp`), max heart rate (`thalach`), and ST depression (`oldpeak`) depending on dataset.

## 🚀 Usage
1. Install dependencies:
   ```bash
   pip install pandas numpy matplotlib scikit-learn graphviz
