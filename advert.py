import streamlit as st
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt 
import joblib 
import plotly.express as px 
import sklearn



data = pd.read_csv("AdvertAndSales.csv")

st.markdown("<h1 style = 'color: #DD5746; text-align: center; font-size: 60px; font-family: Monospace'>ADVERT SALES PREDICTOR</h1>", unsafe_allow_html = True)
st.markdown("<h4 style = 'margin: -30px; color: #FFC470; text-align: center; font-family: Serif '>Built by BLESSING</h4>", unsafe_allow_html = True)
st.markdown("<br>", unsafe_allow_html=True)


st.image("pngwing.com (5).png")
st.divider()



st.markdown("<h2 style = 'color: #F7C566; text-align: center; font-family: montserrat '>Background Of Study</h2>", unsafe_allow_html = True)
st.markdown('Advertising plays a pivotal role in shaping consumer awareness and driving sales. Businesses allocate significant resources to advertising, aiming to reach target audiences and communicate value propositions effectively. However, quantifying the direct impact of advertising on sales performance remains a challenge, with debates surrounding its cost-effectiveness and long-term benefits. Understanding the relationship between advertising efforts and sales outcomes is essential for optimizing marketing strategies and ensuring a positive return on investment (ROI). This study seeks to examine how advertising influences consumer purchasing behavior and contributes to sales growth, providing actionable insights for businesses to maximize their marketing efficiency.')

st.divider()

st.dataframe(data, use_container_width=True)

st.sidebar.image("pngwing.com (4).png", caption="Welcome User")
st.divider()


tv = st.sidebar.number_input('Television advert exp', min_value=0.0, max_value=10000.0, value=data.TV.median())
radio = st.sidebar.number_input('Radio advert exp', min_value=0.0, max_value=10000.0, value=data.Radio.median())
socials = st.sidebar.number_input('Social media exp', min_value= 0.0, max_value = 10000.0, value=data['Social Media'].median())
infl = st.sidebar.selectbox('Type of Influencer', data.Influencer.unique(), index=1)

#User input
inputs = {
    'TV' : [tv],
    'Radio' : [radio],
    'Social Media' : [socials],
    'Influencer' : [infl]
}

inputVar = pd.DataFrame(inputs)
st.divider()
st.header('User Input')
st.dataframe(inputVar)


#transform the user inputs, import the transformers
tv_scaler = joblib.load('Tv_scaler.pkl')
radio_scaler = joblib.load('Radio_scaler.pkl')
social_scaler = joblib.load('Social Media_scaler.pkl')
influencer_encoder = joblib.load('Influencer_encoder.pkl')


#use the imported transformers to transform the user input
inputVar['TV'] = tv_scaler.transform(inputVar[['TV']])
inputVar['Radio'] = radio_scaler.transform(inputVar[['Radio']])
inputVar['Social Media'] = social_scaler.transform(inputVar[['Social Media']])
inputVar['Influencer'] = influencer_encoder.transform(inputVar[['Influencer']])

#Bringing in the model
model = joblib.load('advertmodel.pkl')

predictbutton = st.button('Push to Predict the Sales')

if predictbutton:
    predicted = model.predict(inputVar)
    st.success(f'the predicted Sales value is {predicted}')







    import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import plotly.express as px
import joblib
import warnings
warnings.filterwarnings('ignore')

# 
data = pd.read_csv('startUp (1).csv')

# Add header and Subheader
st.markdown("<h1 style = 'color: #FFBC4C; text-align: center; font-size: 60px; font-family: Monospace'>STARTUP PREDICTOR</h1>", unsafe_allow_html = True)
st.markdown("<h4 style = 'margin: -30px; color: #B12C00; text-align: center; font-family: Serif '>Built by CHARITY</h4>", unsafe_allow_html = True)
st.markdown("<br>", unsafe_allow_html=True)

# Add an image
st.image('pngwing.com (3).png')
st.divider()

# Add Project Problem Statement
st.markdown("<h2 style = 'color: #F7C566; text-align: center; font-family: montserrat '>Background Of Study</h2>", unsafe_allow_html = True)
st.markdown("<p>By analyzing a diverse set of parameters, including Market Expense, Administrative Expense, and Research and Development Spending, our team seeks to develop a robust predictive model that can offer valuable insights into the future financial performance of startups. This initiative not only empowers investors and stakeholders to make data-driven decisions but also provides aspiring entrepreneurs with a comprehensive framework to evaluate the viability of their business models and refine their strategies for long-term success</p>", unsafe_allow_html=True)
st.divider()

# Sidebar design (to put what you want on the side)
st.sidebar.image('pngwing.com (4).png')

# Markdowm is for space
st.sidebar.markdown("<br>", unsafe_allow_html=True)
st.sidebar.markdown("<br>", unsafe_allow_html=True)
st.sidebar.markdown("<br>", unsafe_allow_html=True)
st.divider()
st.header('Project Data')
st.dataframe(data, use_container_width = True)

# user inputs
rd_spend = st.sidebar.number_input('Research and Development Expense', data['R&D Spend'].min(), data['R&D Spend'].max())
admin = st.sidebar.number_input('Administrative Expense', data['Administration'].min(), data['Administration'].max())
mkt = st.sidebar.number_input('Marketing Expense', data['Marketing Spend'].min(), data['Marketing Spend'].max())
state = st.sidebar.selectbox('Company Location', data['State'].unique())

# import transformers
admin_scaler = joblib.load('Administration_scaler.pkl')
mkt_scaler = joblib.load('Marketing Spend_scaler.pkl')
rd_scaler = joblib.load('R&D Spend_scaler.pkl')
state_encoder = joblib.load('state_encoder.pkl')

# user input dataframe
user_input = pd.DataFrame()
user_input['R&D Spend'] = [rd_spend]
user_input['Administration'] = [admin]
user_input['Marketing Spend'] = [mkt]
user_input['State'] = [state]

st.markdown("<b>", unsafe_allow_html = True)
st.header('input Variable')
st.dataframe(user_input, use_container_width = True)

# tarnsform user input according to training scale and encoding
user_input['R&D Spend'] = rd_scaler.transform(user_input[['R&D Spend']])
user_input['Administration'] = admin_scaler.transform(user_input[['Administration']])
user_input['Marketing Spend'] = mkt_scaler.transform(user_input[['Marketing Spend']])
user_input['State'] = state_encoder.transform(user_input[['State']])

model = joblib.load('StartUpmodel.pkl')

if st.button('Predict Profitability'):
    predicted_profit = model.predict(user_input)
    st.success(f"Your predicted profit is {predicted_profit[0].round(2)}")
    st.snow()