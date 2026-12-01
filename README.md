# Fake Product Review Spotter

A simple Machine Learning web application that predicts whether a
product review is **Real** or **Fake**. Users can paste a review into
the app and receive a prediction.

## Project Overview

Online shopping customers often depend on product reviews when deciding
what to buy. However, some reviews may be misleading or artificially
generated. This project uses Natural Language Processing (NLP) and
Machine Learning to analyse review text and classify it as real or fake.

The application uses **TF-IDF** to convert review text into numerical
features and a **Logistic Regression** classifier to make predictions. A
simple interface is built with **Streamlit**.

## Features

-   Enter or paste a product review.
-   Predict whether the review is Real or Fake.
-   Process review text using TF-IDF.
-   Display the prediction through a simple Streamlit interface.

## Technologies Used

-   **Python** -- programming language
-   **Pandas** -- loading and handling the dataset
-   **Streamlit** -- web application interface
-   **Scikit-learn** -- machine learning tools
-   **TF-IDF Vectorizer** -- converts text into numerical features
-   **Logistic Regression** -- classification algorithm

## Project Structure

``` text
Fake-Product-Review-Spotter/
│
├── app.py          # Main Streamlit application
├── reviews.csv     # Dataset used to train the model
└── README.md       # Project documentation
```

> If your Python file has a different name, replace `app.py` in the
> commands below with its actual name.

## Dataset

The application expects a CSV file named `reviews.csv` with these
columns:

  Column    Description
  --------- ---------------------
  `text_`   The review text
  `label`   The review category

The labels used in the project are:

-   `CG` -- Fake review
-   `OR` -- Real/original review

Make sure the dataset is in the same folder as the Python application.

## Installation

1.  Install Python on your computer.
2.  Download or clone this project.
3.  Open a terminal in the project folder.
4.  Install the required libraries:

``` bash
pip install pandas streamlit scikit-learn
```

## How to Run

Run the Streamlit application using:

``` bash
streamlit run app.py
```

Streamlit will provide a local URL in the terminal. Open that URL in
your web browser to use the application.

## How It Works

1.  **Load dataset:** The application reads the review data from
    `reviews.csv`.
2.  **Prepare text:** TF-IDF converts review text into numerical
    features that the model can process.
3.  **Train model:** Logistic Regression learns patterns from the
    labelled reviews.
4.  **Enter a review:** The user pastes a product review into the
    application.
5.  **Predict:** The trained model predicts whether the review is Real
    or Fake.

## Limitations

-   Predictions are estimates, not guaranteed proof that a review is
    genuine or fake.
-   Accuracy depends on the quality, size, and representativeness of the
    training dataset.
-   The model may make mistakes on unfamiliar writing styles, languages,
    or topics.
-   A text-only model cannot independently verify who wrote a review or
    whether the reviewer actually purchased the product.

## Future Improvements

-   Show prediction confidence or probability.
-   Improve performance with a larger and more diverse dataset.
-   Add support for more languages.
-   Evaluate the model using accuracy, precision, recall, and F1-score.
-   Improve the interface and allow users to analyse multiple reviews.

## Project Objective

The objective of this project is to demonstrate how Machine Learning and
NLP can be used to identify potentially misleading product reviews and
help online shoppers make more informed decisions.

------------------------------------------------------------------------

**Note:** This is an educational project. Its predictions should be
treated as guidance, not as a definitive judgement about a review.
