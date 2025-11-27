# Music Danceability AI

This project has on purpose to create a model, that can analize data about music and predict it's danceability on scale from 0 to 1, where 0 is not danceable and 1 is very danceable.

For learning here was used ["Spotify 1.2M+ Songs"](https://www.kaggle.com/datasets/rodolfofigueroa/spotify-12m-songs) dataset from Kaggle.

## Table of Contents

- [Installation](#installation)
- [Usage](#usage)
- [Features](#features)

## Installation

To install the project, follow these steps:

1. Clone the repository: `git clone https://github.com/your-username/spotify-danceability-ai.git`
2. Navigate to the project directory: `cd spotify_danceability_ai`

Make sure you have Node.js and npm installed on your machine before proceeding with the installation.

## Usage

In the folder "pipeline" there are two scripts - test_model and train_model. Ypu can use second for training your model and first for testing it on the new data.

Data(train and test) should be placed in folder "data". The data files should be named "train.csv" and "test.csv" accordingly. Also in this folder predictions will be saved.

To run the training or testing there is script in "run.py", where you can train and test different models.

## Features

For the modeling there are 3 models that suits great for this task:
- XGBoost;
- LightGBM;
- Neural Network.