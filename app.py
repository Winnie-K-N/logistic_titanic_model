import streamlit as st
import pandas as pd
import joblib

#Load the trained model
model = joblib.load('model_dep.pk1')
scaler = joblib.load('scaler_dep.pk1')
encoder = joblib.load('sex_encoder.pk1')

#application title and description
st.title ("Titanic Survival Prediction")
st.write("This application predicts whether a passanger survived the Titanic disaster")

st.write ("Please enter the passenger's details below:")

#input fields for user to enter passenger details
pclass = st.selectbox("Passenger Class (1 = 1st, 2 = 2nd, 3 = 3rd)", [1, 2, 3])
sex = st.selectbox("Sex", ["male", "female"])
age = st.number_input("Age", min_value=1, max_value=100, value=30)
sibsp = st.slider("Number of Siblings/Spouses Aboard", 0, 10, 0)
parch = st.slider("Number of Parents/Children Aboard", 0, 10, 0)
fare = st.slider("Fare", 0.0, 500.0, 32.0)
embarked = st.selectbox("Port of Embarkation (C = Cherbourg, Q = Queenstown, S = Southampton)", ["C", "Q", "S"])

#sex encoding
sex=encoder.transform([sex])[0]
#embarked encoding
embarked_Q= 1 if embarked == 'Q' else 0
embarked_S= 1 if embarked == 'S' else 0

#button prediction from array
if st.button("Predict Survival"):
    #create array for prediction
    input_data = [[pclass, sex, age, sibsp, parch, fare, embarked_Q, embarked_S]]
    #scale the input data
    input_data_scaled = scaler.transform(input_data)
    #make prediction
    prediction = model.predict(input_data_scaled)
    #display prediction
    if prediction[0] == 1:
        st.success("The passenger is likely to survive.")
    else:
        st.error("The passenger is unlikely to survive.")



