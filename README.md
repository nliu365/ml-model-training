# ML Model Training Project

This repository contains a comprehensive collection of Jupyter notebooks for machine learning model training, covering various aspects of the ML pipeline from data preprocessing to model deployment.

## 📚 Project Overview

This project demonstrates end-to-end machine learning workflows, including data preprocessing, feature engineering, model training, and deployment using AWS SageMaker. The notebooks are designed to be educational and practical, covering both fundamental ML concepts and advanced deployment techniques.

## 🗂️ Notebooks

### Data Preprocessing & Feature Engineering

- **13-Feature extraction and feature selection with Principal Component Analysis and Variance Threshold.ipynb**
  - Demonstrates dimensionality reduction techniques
  - Covers PCA implementation and variance thresholding
  - Shows how to select the most important features

- **15-Encoding categorical values.ipynb**
  - Covers various categorical encoding methods
  - Includes one-hot encoding, label encoding, and target encoding
  - Demonstrates best practices for handling categorical variables

- **16-Numerical Engineering.ipynb**
  - Focuses on numerical feature engineering
  - Covers scaling, normalization, and transformation techniques
  - Shows how to handle outliers and create derived features

- **17-Text Feature Editing.ipynb**
  - Text preprocessing and feature extraction
  - Covers tokenization, vectorization, and text cleaning
  - Demonstrates NLP techniques for ML applications

### Model Training & Evaluation

- **Linear Regression with KNN Imputer.ipynb**
  - Implements linear regression with KNN imputation
  - Shows how to handle missing values in numerical data
  - Demonstrates model evaluation and validation

### AWS SageMaker Integration

- **sagemaker workflow.ipynb**
  - End-to-end SageMaker workflow implementation
  - Covers model training, evaluation, and deployment
  - Shows how to use SageMaker's built-in algorithms

- **sagermker tuning job.ipynb**
  - Hyperparameter tuning with SageMaker
  - Demonstrates automated ML optimization
  - Shows how to configure and monitor tuning jobs

## 🚀 Getting Started

### Prerequisites

- Python 3.7+
- Jupyter Notebook or JupyterLab
- Required Python packages (install via pip):
  ```bash
  pip install pandas numpy scikit-learn matplotlib seaborn
  pip install boto3 sagemaker
  pip install jupyter
  ```

### AWS Setup (for SageMaker notebooks)

1. Install AWS CLI and configure credentials:
   ```bash
   aws configure
   ```

2. Ensure you have appropriate IAM permissions for SageMaker services

3. Set up your SageMaker execution role

### Running the Notebooks

1. Clone this repository:
   ```bash
   git clone <repository-url>
   cd ml-model-training
   ```

2. Start Jupyter:
   ```bash
   jupyter notebook
   ```

3. Open the desired notebook and run cells sequentially

## 📖 Learning Path

For beginners, we recommend following this order:

1. Start with **Linear Regression with KNN Imputer** to understand basic ML concepts
2. Move to **Encoding categorical values** and **Numerical Engineering** for data preprocessing
3. Learn **Feature extraction and feature selection** for dimensionality reduction
4. Explore **Text Feature Editing** for NLP applications
5. Finally, dive into **SageMaker workflow** and **tuning job** for production deployment

## 🔧 Key Features

- **Comprehensive Coverage**: From basic preprocessing to advanced deployment
- **Practical Examples**: Real-world scenarios and best practices
- **AWS Integration**: SageMaker workflows for scalable ML
- **Educational**: Clear explanations and step-by-step guidance
- **Production Ready**: Includes deployment and optimization techniques

## 📊 Technologies Used

- **Python**: Core programming language
- **Scikit-learn**: Machine learning algorithms and preprocessing
- **Pandas & NumPy**: Data manipulation and numerical computing
- **Matplotlib & Seaborn**: Data visualization
- **AWS SageMaker**: ML platform and deployment
- **Jupyter**: Interactive development environment

## 🤝 Contributing

Contributions are welcome! Please feel free to submit pull requests or open issues for:

- Bug fixes
- New features
- Documentation improvements
- Additional examples

## 📝 License

This project is open source and available under the [MIT License](LICENSE).

## 📞 Support

If you have questions or need help with any of the notebooks:

1. Check the notebook comments and markdown cells for explanations
2. Review the code comments for implementation details
3. Open an issue in this repository
4. Refer to the official documentation of the libraries used

## 🔗 Additional Resources

- [Scikit-learn Documentation](https://scikit-learn.org/)
- [AWS SageMaker Documentation](https://docs.aws.amazon.com/sagemaker/)
- [Pandas Documentation](https://pandas.pydata.org/)
- [Jupyter Documentation](https://jupyter.org/)

---

**Happy Learning! 🎓**
