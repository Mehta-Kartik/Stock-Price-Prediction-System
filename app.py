# print("Jay Ganesh")
import numpy as np
import pandas as pd
import yfinance as yf
from keras.models import load_model
import streamlit as st
import matplotlib.pyplot as plt
from datetime import date
model=load_model('D:\Project1\Stock Price Prediction System\Stock Predictions Model.keras')
st.header('Stock Price Prediction System')
stock=st.text_input('Enter Stock System','RPOWER.BO')
start='2012-01-01'
end=date.today()
data=yf.download(stock,start,end)
st.subheader('Stock Data')
st.write(data)
data_train = pd.DataFrame(data.Close[0: int(len(data)*0.80)])
data_test = pd.DataFrame(data.Close[int(len(data)*0.80): len(data)])
from sklearn.preprocessing import MinMaxScaler
scaler=MinMaxScaler(feature_range=(0,1))
scaler.fit(data_train)
ps_100_days=data_train.tail(100)
data_test=pd.concat([ps_100_days,data_test],ignore_index=True)
data_test_scaler=scaler.fit_transform(data_test)

st.subheader('Price vs MA50')
ma_50_days=data.Close.rolling(50).mean()

fig1=plt.figure(figsize=(10,10))
plt.plot(ma_50_days,'r',label='MA50')
plt.plot(data.Close,'g')
plt.legend()
# plt.show() 
st.pyplot(fig1)

st.subheader('Price vs MA50 vs MA100')
ma_100_days=data.Close.rolling(100).mean()

fig2=plt.figure(figsize=(10,10))
plt.plot(ma_50_days,'b',label='MA50')
plt.plot(ma_100_days,'r',label='MA100')
plt.plot(data.Close,'g')
plt.legend()
# plt.show()
st.pyplot(fig2)

st.subheader('Price vs MA100 vs MA200')
ma_200_days=data.Close.rolling(200).mean()

fig3=plt.figure(figsize=(10,10))
plt.plot(ma_100_days,'b',label='MA100')
plt.plot(ma_200_days,'r',label='MA200')
plt.plot(data.Close,'g')
plt.legend()
# plt.show() 
st.pyplot(fig3)

x = []
y = []

for i in range(100, data_test_scaler.shape[0]):
    x.append(data_test_scaler[i-100:i])
    y.append(data_test_scaler[i,0])

x,y=np.array(x),np.array(y)

predict=model.predict(x)

# scale=1/scaler.scale_
# predict=predict*scale
# y=y*scale
predict = scaler.inverse_transform(predict)
y = scaler.inverse_transform(y.reshape(-1, 1))
y = y.flatten()

st.subheader('Original Price vs Predicted Price')
fig4=plt.figure(figsize=(10,10))
plt.plot(predict,'r',label='Predicted Price')
plt.plot(y,'b',label='Original Price')
plt.xlabel('Time')
plt.ylabel('Price')
plt.legend()
st.pyplot(fig4)


#Predicting future

# future_days = 2  # Number of days you want to predict
# input_seq = data_test_scaler[-16:].reshape(1,16, 1)
# forecast = []

# for _ in range(future_days):
#     pred = model.predict(input_seq)[0][0]
#     forecast.append(pred)
#     input_seq = np.append(input_seq[:,1:,:], [[[pred]]], axis=1)

# forecast = np.array(forecast).reshape(-1, 1)
# forecast = scaler.inverse_transform(forecast).flatten()

# # Prepare future dates
# last_date = data.index[-1]
# future_dates = [last_date + pd.Timedelta(days=i+1) for i in range(future_days)]
# future_df = pd.DataFrame({'Date': future_dates, 'Predicted Price': forecast.flatten()})

# st.subheader('Future Price Prediction')
# st.write(future_df)

# # Plot alongside existing data
# fig5 = plt.figure(figsize=(10, 6))
# plt.plot(data.index, data['Close'], label='Historical Price', color='g')
# plt.plot(future_df['Date'], future_df['Predicted Price'], label='Future Prediction', color='m', linestyle='dashed')
# plt.legend()
# plt.title('Historical and Future Stock Price Prediction')
# plt.xlabel('Date')
# plt.ylabel('Price')
# st.pyplot(fig5)
