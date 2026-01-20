import streamlit as st
import numpy as np
import pandas as pd
import joblib
from word2number import w2n

#load model
model=joblib.load(r"C:\Users\USER\model5.pkl")
label1=joblib.load(r"C:\Users\USER\label1.pkl")
label2=joblib.load(r"C:\Users\USER\label2.pkl")
label3=joblib.load(r"C:\Users\USER\label3.pkl")
scaler=joblib.load(r"C:\Users\USER\scaler.pkl")

st.title('Credit card approval prediction')
st.write('fill the details below  :')

Gender=st.selectbox('select Gender',['Male','Female','Other'])
Age=st.number_input('Age',min_value=21,max_value=100)
Annual_income=st.number_input('Annual income')
Employment_Status=st.selectbox('Employment status',['Salaried','Self-Employed','Unemployed','Student'])
Marital_Status=st.selectbox('marital status',['Single','Married','Divorced','Widowed'])
Credit_Score=st.number_input('credit score',min_value=300,max_value=900)
Existing_Debt=st.number_input('total debt',min_value=0,max_value=10000000)
Loan_Amount_Requested=st.number_input('loan requested amount',min_value=1000,max_value=100000)
Num_Credit_Cards=st.number_input('number of credit cards',min_value=0,max_value=1000)
Default_History=st.number_input('Default History',min_value=0,max_value=100)


Gender=label1.transform([Gender])[0]
Employment_Status=label2.transform([Employment_Status])[0]
Marital_Status=label3.transform([Marital_Status])[0]


#predict
if st.button('Predict'):
    input_data = np.array([[Gender, Age, Annual_income,
                            Employment_Status, Marital_Status,
                            Credit_Score, Existing_Debt,
                            Loan_Amount_Requested,
                            Num_Credit_Cards, Default_History]])

    # Scale data
    input_scaled = scaler.transform(input_data)

    prediction = model.predict(input_scaled)[0]

    if prediction == 0:
        st.markdown("<h2 style='color:green;'>APPROVED </h2>", unsafe_allow_html=True)
    else:
        st.markdown("<h2 style='color:red;'>REJECTED </h2>", unsafe_allow_html=True)
