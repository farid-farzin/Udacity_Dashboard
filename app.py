from flask import Flask, render_template, jsonify, request
import pandas as pd
import plotly.io as pio
import plotly.offline as offline_py
import numpy as np
from data.sp500 import SP500
from portfolio.factor_model import FactorModel
from portfolio.nlp_on_financial_statments import NlpOnFinancialStatements
from portfolio.smart_beta import SmartBata
from strategy.breakout_strategy import Breakout_Strategy
from strategy.trading_with_momentum import MomentumTrading
import requests

app = Flask(__name__)

tickers = SP500.load_tickers()


@app.route("/", methods=["GET", "POST"])
def home():
    selected_ticker = request.form.get('ticker', 'AAPL')  # Default to 'AAPL' if no ticker is selected
    
    # render template with plot divs
    return render_template("index.html", tickers=tickers)


@app.route("/momentum", methods=["GET", "POST"])
def momentum():    
    selected_ticker = request.form.get('ticker', 'AAPL')  # Default to 'AAPL' if no ticker is selected

    sp500 = SP500()
    df, close, high, low = sp500.load_data()

    mt=MomentumTrading()
    rows = mt.run(selected_ticker, close)    


    # render template with plot divs
    return render_template("momentum.html", rows=rows, tickers=tickers)

@app.route("/breakout", methods=["GET", "POST"])
def breakout():    
    selected_ticker = request.form.get('ticker', 'AAPL')  # Default to 'AAPL' if no ticker is selected

    sp500 = SP500()

    df, close, high, low = sp500.load_data()


    brkot=Breakout_Strategy(close, high, low, selected_ticker)
    rows = brkot.run()    


    # render template with plot divs
    return render_template("breakout.html", rows=rows, tickers=tickers)

@app.route("/smart_beta", methods=["GET", "POST"])
def smart_beta():    
    selected_ticker = request.form.get('ticker', 'AAPL')  # Default to 'AAPL' if no ticker is selected

    sp500 = SP500()

    df, close, volume, dividends = sp500.load_data_with_dividends()

    smartBeta=SmartBata(df, close, volume, dividends)
    rows = smartBeta.run()    


    # render template with plot divs
    return render_template("smart_beta.html", rows=rows, tickers=tickers)


@app.route("/alpha_research", methods=["GET", "POST"])
def alpha_research():   
    factrorModel= FactorModel()
    rows = factrorModel.run()    


    # render template with plot divs
    return render_template("alpha_research.html", rows=rows)


@app.route("/nlp_on_financial_statments", methods=["GET", "POST"])
def nlp_on_financial_statments():   
    nlpOnFinancialStatements= NlpOnFinancialStatements()
    rows = nlpOnFinancialStatements.run()    


    # render template with plot divs
    return render_template("nlp_on_financial_statments.html", rows=rows)


def plot_layout(title, xaxis_range):

        # Define the layout
        layout = dict(
            title=title,
            autosize=True,
            width=1920,
            height=1080,
            margin=dict(l=50, r=50, t=50, b=50),
            template="plotly_dark",
            uirevision='constant',
            xaxis_range=xaxis_range,
            yaxis=dict(fixedrange=False),
            xaxis=dict(rangemode="tozero", fixedrange=False),
        )
        return layout




CLIENT_ID = 'A2UIsbwZHLcSlgMCQHKh2bhopwbaLAbD'
CLIENT_SECRET = 'b746a57ad98843cc85cddc1f3d8c'
TOKEN_URL = 'https://api.corelogic.asia/access/oauth/token'
API_URL = 'https://api.corelogic.asia/property-api/data'

def get_token():
    payload = {
        'grant_type': 'client_credentials',
        'client_id': CLIENT_ID,
        'client_secret': CLIENT_SECRET
    }
    response = requests.post(TOKEN_URL, data=payload)
    return response.json()['access_token']

@app.route('/growth_rates', methods=['GET'])
def growth_rates():
    suburb = request.args.get('suburb', '')
    token = get_token()
    headers = {'Authorization': f'Bearer {token}'}
    params = {'suburb': suburb, 'property_type': 'house,townhouse', 'time_frame': '5years'}
    response = requests.get(API_URL, headers=headers, params=params)
    return jsonify(response.json())


  
if __name__ == "__main__":
    app.run(debug=True)
