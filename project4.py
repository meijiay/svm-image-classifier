"""
SVM Image Classifier

a binary image classification model implemented using
scikit-learn with an RBF Support Vector Machine (SVM).
"""

import numpy as np
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

'''trains model using training data

svm w rbf kernel bc data is not linearly separable, and rbf kernel lets model create curve boundary

added standardscaler so features are normalized'''

def train_model(X, y):

    #pipeline: first scale data, then train svm
    model = make_pipeline(
        StandardScaler(),

        #c=100 - how much the model tries to fit data
        #gamma=1.5 - how tight the decision boundary curves
        SVC(kernel="rbf", C=100.0, gamma=1.5)
    )

    model.fit(X, y) #fit model to training points and labels
    return model

'''use trained model to predict labels for test data

model output int (0 or 1), autograder require prediction stored as np.int32

therefore convert output before return'''

def run_model(model, X):
    y_pred = model.predict(X) #predict class for test point
    return y_pred.astype(np.int32) #convert to required type for autograder


#load training data n label
X_train = np.load('data_train.npy')
y_train = np.load('label_train.npy')

model = train_model(X_train, y_train) #train model using training data


X_test = np.load('data_test.npy') #load test data 
y_test = run_model(model, X_test) #run model on test data to get predictions


#autograder checks: correct shape n dtype
assert y_test.shape == (len(X_test),) and y_test.dtype == np.int32


#print predictions one per line
for y in y_test:
    print(y)
