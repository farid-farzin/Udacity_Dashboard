import cvxpy as cvx
import numpy as np
import pandas as pd
import time

from sklearn.decomposition import PCA
import project_tests
import os
import helper.alpha_research_helper as alfa_helper
import zipline
from zipline.data import bundles
from zipline.pipeline import Pipeline
from zipline.pipeline.factors import AverageDollarVolume
from zipline.utils.calendar_utils import get_calendar
from zipline.data.bundles import load 
from zipline.utils.run_algo import load_extensions
from zipline.pipeline.domain import US_EQUITIES, GENERIC
from zipline.pipeline.data import USEquityPricing
from zipline.pipeline.loaders import USEquityPricingLoader
from zipline.data.data_portal import DataPortal
import helper.main as helper 
import plotly.tools as tls
import plotly.graph_objs as go
import numpy as np
import base64
from io import BytesIO
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from zipline.pipeline.factors import Returns
from zipline.pipeline.factors import SimpleMovingAverage
import alphalens as al
from pandas.tseries.offsets import BDay
from pandas import Timestamp, NaT
import concurrent.futures
from plotly.subplots import make_subplots
import warnings
from scipy.stats import mode
from abc import ABC, abstractmethod
import cvxpy as cp

# Suppress the specific warning
warnings.filterwarnings("ignore", category=FutureWarning, message=".*the default behavior of `mode` typically preserves the axis.*")


class FactorModel:
    def __init__(self):
        self.rows = []
        self.deta_bundle()

#https://emergtex.atlassian.net/browse/AI4T-75
    def deta_bundle(self):        
        '''Data Bundle
        We'll be using Zipline to handle our data. We've created a end of day data bundle for 
        this project. Run the cell below to register this data bundle in zipline.
        '''
        os.environ['ZIPLINE_ROOT'] = os.path.join(os.path.expanduser('~'), '.zipline')

        ingest_func = bundles.csvdir.csvdir_equities(['daily'], os.environ['ZIPLINE_ROOT'])
        bundles.register(alfa_helper.EOD_BUNDLE_NAME, ingest_func)


    
    def get_previous_trading_day(self, date, sessions):
        # Convert the date to ensure it is a Timestamp
        date = pd.Timestamp(date, tz='UTC')
        
        # Find the previous trading session if the provided date is not a valid session
        if date not in sessions:
            previous_sessions = sessions[sessions < date]
            if not previous_sessions.empty:
                return previous_sessions[-1]
            else:
                raise ValueError("No previous trading session available before the given date")
        return date
    #https://emergtex.atlassian.net/browse/AI4T-76
    def pipeline_engine(self):        
        self.universe = AverageDollarVolume(window_length=120).top(500) # Zipline Pipeline SCREEN / FACTOR to exclude unwanted data (top 500 assets each day for 120 days average dollor value of closing prices for each stock)
        self.trading_calendar = get_calendar('NYSE') 
        self.bundle_data = bundles.load(alfa_helper.EOD_BUNDLE_NAME)
        self.engine = alfa_helper.build_pipeline_engine(self.bundle_data, self.trading_calendar)
        
        self.assets = self.bundle_data.asset_finder.retrieve_all(self.bundle_data.asset_finder.sids)
        for asset in self.assets:
            print(asset.sid, asset.symbol, asset.exchange, asset.country_code)
        # universe_end_date = pd.Timestamp('2016-01-05', tz='UTC')

        # equities = self.bundle_data.asset_finder.equities_sids
        sessions = self.bundle_data.equity_daily_bar_reader.sessions

        if not sessions.empty:
            latest_session = sessions[-1]
            print(f"Latest session in the bundle: {latest_session}")

            # Now set this as your universe_end_date
            self.universe_end_date = pd.Timestamp(latest_session).tz_localize(None)
            
            # Ensure start date is a valid trading session
            self.universe_end_date = self.get_previous_trading_day(self.universe_end_date, sessions)

            self.universe_start_date =   self.universe_end_date
            # self.universe_start_date =  self.universe_end_date - pd.DateOffset(years=1) 
        else:
            print("No sessions found in the bundle.")

        print(f"universe_end_date type: {type(self.universe_end_date)}")



        self.pipeline = Pipeline(screen=self.universe, domain = US_EQUITIES)
        graph = self.pipeline.show_graph(format='png')
        # Save the graph as a PNG file
        with open('pipeline_graph.png', 'wb') as f:
            f.write(graph.data)


        self.universe_tickers = self.engine\
            .run_pipeline(
                self.pipeline,
                start_date = self.universe_start_date,
                end_date = self.universe_end_date)\
            .index.get_level_values(1)\
            .values.tolist()
            


    #https://emergtex.atlassian.net/browse/AI4T-77
    # ### View Data
    # With the pipeline engine built, let's get the stocks at the end of the period in the universe we're using. We'll use these tickers to generate the returns data for the our risk model.
    def print_raw_data(self):
        self.pipeline_engine()

        # Check if universe_tickers contains Equity objects and extract their symbols
        if self.universe_tickers and isinstance(self.universe_tickers[0], zipline.assets._assets.Equity):
            processed_data = [[equity.symbol for equity in self.universe_tickers]]
        else:
            # If it's not a list of Equity objects, use the data as is
            processed_data = self.universe_tickers

        self.rows.append(helper.html_header("Universe Tickers",1))

        # Now, processed_data is in a format that html_table can handle
        self.rows.append(helper.html_table(processed_data))



        
    '''
    Get Returns
    '''
#https://emergtex.atlassian.net/browse/AI4T-80
    def get_pricing(self, assets, start_date, end_date, field='close'):

        first_trading_day=self.bundle_data.equity_daily_bar_reader.first_trading_day

        #####
        # # Print first_trading_day to debug
        # print(f"First trading day before conversion: {first_trading_day} (type: {type(first_trading_day)})")

        # Ensure first_trading_day is a pandas Timestamp with UTC timezone
        if first_trading_day is not None:
            if not isinstance(first_trading_day, pd.Timestamp):
                first_trading_day = pd.Timestamp(first_trading_day)
            if first_trading_day.tzinfo is None:
                first_trading_day = first_trading_day.tz_localize('UTC')
            else:
                first_trading_day = first_trading_day.tz_convert('UTC')

        # # Print first_trading_day after conversion
        # print(f"First trading day after conversion: {first_trading_day} (type: {type(first_trading_day)})")

        #####
#https://emergtex.atlassian.net/browse/AI4T-79
        self.data_portal = DataPortal(
            asset_finder = self.bundle_data.asset_finder,
            trading_calendar = self.trading_calendar,
            first_trading_day = first_trading_day,
            equity_minute_reader = None,
            equity_daily_reader = self.bundle_data.equity_daily_bar_reader, # to create a data loader from a bcolz equity pricing directory 
            adjustment_reader = self.bundle_data.adjustment_reader) # a SQLite adjustments path
        

        end_dt = pd.Timestamp(end_date.strftime('%Y-%m-%d'), tz='utc')
        start_dt = pd.Timestamp(start_date.strftime('%Y-%m-%d'), tz='utc')

        # Adjust if the start or end date is not a trading session
        if not self.trading_calendar.is_session(end_dt):
            end_dt = self.trading_calendar.previous_session_label(end_dt)
        if not self.trading_calendar.is_session(start_dt):
            start_dt = self.trading_calendar.next_session_label(start_dt)

        # Get the index locations for start and end dates in the trading calendar
        end_loc = self.trading_calendar.closes.index.get_loc(end_dt)
        start_loc = self.trading_calendar.closes.index.get_loc(start_dt)

        # Calculate the number of bars
        bar_count = end_loc - start_loc
#https://emergtex.atlassian.net/browse/AI4T-78
        # Fetch the historical data
        return self.data_portal.get_history_window(
            assets=assets,
            end_dt=end_dt,
            bar_count=1000, #bar_count,
            frequency='1d',
            field=field,
            data_frequency='daily')
    


    def get_pricing_yearly(self, assets, start_date, end_date, field='close', frequency='yearly'):
        """
        Fetch pricing data for the given assets and date range.

        Parameters
        ----------
        assets : list
            List of asset tickers.
        start_date : datetime
            Start date for the pricing data.
        end_date : datetime
            End date for the pricing data.
        field : str
            Field to fetch (e.g., 'close').
        frequency : str
            Frequency of the data ('daily', 'yearly').

        Returns
        -------
        pricing_data : DataFrame
            Pricing data for the specified frequency.
        """
        first_trading_day = self.bundle_data.equity_daily_bar_reader.first_trading_day

        # Ensure first_trading_day is a pandas Timestamp with UTC timezone
        if first_trading_day is not None:
            if not isinstance(first_trading_day, pd.Timestamp):
                first_trading_day = pd.Timestamp(first_trading_day)
            if first_trading_day.tzinfo is None:
                first_trading_day = first_trading_day.tz_localize('UTC')
            else:
                first_trading_day = first_trading_day.tz_convert('UTC')

        # Adjust start and end dates to trading sessions
        start_dt = pd.Timestamp(start_date.strftime('%Y-%m-%d'), tz='utc')
        end_dt = pd.Timestamp(end_date.strftime('%Y-%m-%d'), tz='utc')

        # Ensure start_dt is not earlier than the first trading day
        if start_dt < first_trading_day:
            start_dt = first_trading_day

        # Ensure start and end dates are within the valid range of trading sessions
        if not self.trading_calendar.is_session(start_dt):
            start_dt = self.trading_calendar.next_session_label(start_dt)
        if not self.trading_calendar.is_session(end_dt):
            end_dt = self.trading_calendar.previous_session_label(end_dt)

        # Generate yearly dates if frequency is 'yearly'
        if frequency == 'yearly':
            yearly_dates = pd.date_range(start=start_dt, end=end_dt, freq='Y')
            yearly_dates = [
                self.trading_calendar.previous_session_label(date)
                for date in yearly_dates
                if date >= first_trading_day and self.trading_calendar.is_session(date)
            ]
        else:
            raise ValueError("Unsupported frequency. Only 'yearly' is supported.")
        
        # Create a data portal to fetch pricing data
        self.data_portal = DataPortal(
            asset_finder=self.bundle_data.asset_finder,
            trading_calendar=self.trading_calendar,
            first_trading_day=first_trading_day,
            equity_minute_reader=None,
            equity_daily_reader=self.bundle_data.equity_daily_bar_reader,  # to create a data loader from a bcolz equity pricing directory 
            adjustment_reader=self.bundle_data.adjustment_reader)  # a SQLite adjustments path

        # Fetch pricing data for the yearly dates by iterating over them
        pricing_data = pd.DataFrame({
            date: self.data_portal.get_history_window(
                assets=assets,
                end_dt=date,
                bar_count=1,  # Fetch only the single day
                frequency='1d',
                field=field,
                data_frequency='daily'
            ).iloc[0] for date in yearly_dates
        }).T
        pricing_data.index = yearly_dates

        return pricing_data

#https://emergtex.atlassian.net/browse/AI4T-82
    def print_5years_return(self,):
        self.print_raw_data()

        self.rows.append(helper.html_header("5-Years Return",1))

        self.five_year_returns = self.get_pricing(
            self.universe_tickers,
            self.universe_end_date - pd.DateOffset(years=5),
            self.universe_end_date).pct_change()[1:].fillna(0)
        
        self.rows.append(helper.html_table_text(self.five_year_returns)) 
        self.factor_example()

    def factor_example(self,):  #this function is not part of the code, it is to show how factor / filter works on a multiindex and pipeline
        # Create a factor that computes the 15-day mean closing price of securities
        mean_close_15 = SimpleMovingAverage(inputs=[USEquityPricing.close], window_length=15)

        # Add the factor to our pipeline
        self.pipeline.add(mean_close_15, "15 Day MCP")


        # Create a filter that returns true whenever the 15-day average closing price is above $100
        high_mean = mean_close_15 > 100
        #Add the filter to our pipeline
        self.pipeline.add(high_mean, 'High Mean')

        # Render the pipeline as a DAG
        graph = self.pipeline.show_graph(format='png')
        # Save the graph as a PNG file
        with open('filter_factor.png', 'wb') as f:
            f.write(graph.data)


     #https://emergtex.atlassian.net/browse/AI4T-81   
    '''
    Statical Risk Model
    '''

    '''
    Fit PCA:
    Principal Components Analysis or PCA. 
    PCA is a technique you can use to represent your data set in terms of hidden latent features or dimensions, 
    and potentially reduce the number of dimensions of your data set by dropping the least informative dimensions. 
    '''

    def fit_pca(self, returns, num_factor_exposures, svd_solver):
        """
        Fit PCA model with returns.

        Parameters
        ----------
        returns : DataFrame
            Returns for each ticker and date
        num_factor_exposures : int
            Number of factors for PCA
        svd_solver: str
            The solver to use for the PCA model

        Returns
        -------
        pca : PCA
            Model fit to returns
        """
        # Create a PCA instance with the specified number of components and solver
        pca = PCA(n_components=num_factor_exposures, svd_solver=svd_solver)
        
        # Fit the PCA model to the returns data
        pca.fit(returns)
        
        return pca
#https://emergtex.atlassian.net/browse/AI4T-83
    def plot_pca(self):
        self.num_factor_exposures = 20
        self.pca = self.fit_pca(self.five_year_returns, self.num_factor_exposures, 'full')

        self.rows.append(helper.html_header("Fit PCA")) 
       
        self.rows.append(helper.html_table(self.pca.components_ )) 

        # Create the bar plot
        fig, ax = plt.subplots()
        ax.bar(np.arange(self.num_factor_exposures), self.pca.explained_variance_ratio_)
        plt.xlabel('Factor Number')
        plt.ylabel('Explained Variance Ratio')
        plt.title('PCA Explained Variance Ratio')

        # Save the plot to a buffer
        buf = BytesIO()
        fig.savefig(buf, format='png')

        # Encode the buffer to a base64 string
        data = base64.b64encode(buf.getbuffer()).decode('ascii')

        # Close the plt object to prevent it from displaying in the notebook
        plt.close(fig)

        self.rows.append(helper.html_image(data)) 

#https://emergtex.atlassian.net/browse/AI4T-84
    def factor_betas(self, factor_beta_indices, factor_beta_columns):
        """
        Get the factor betas from the PCA model.

        Parameters
        ----------
        pca : PCA
            Model fit to returns
        factor_beta_indices : 1 dimensional Ndarray
            Factor beta indices
        factor_beta_columns : 1 dimensional Ndarray
            Factor beta columns

        Returns
        -------
        factor_betas : DataFrame
            Factor betas
        """
        assert len(factor_beta_indices.shape) == 1
        assert len(factor_beta_columns.shape) == 1
        
        # Extract the components (factor betas/loadings) from the PCA model
        components = self.pca.components_.T

        # Create a DataFrame for the factor betas
        factor_betas = pd.DataFrame(components, index=factor_beta_indices, columns=factor_beta_columns)

        return factor_betas



    def print_factor_betas(self):
        self.rows.append(helper.html_header("Risk Model - Factor Betas",1))

        self.risk_model = {}
        self.risk_model['factor_betas'] = self.factor_betas(self.five_year_returns.columns.values, np.arange(self.num_factor_exposures))

        
        
        self.rows.append(helper.html_table_text(self.risk_model['factor_betas'])) 

    #https://emergtex.atlassian.net/browse/AI4T-85
    def factor_returns(self, returns, factor_return_indices, factor_return_columns):
        """
        Get the factor returns from the PCA model.

        Parameters
        ----------
        pca : PCA
            Model fit to returns
        returns : DataFrame
            Returns for each ticker and date
        factor_return_indices : 1 dimensional Ndarray
            Factor return indices
        factor_return_columns : 1 dimensional Ndarray
            Factor return columns

        Returns
        -------
        factor_returns : DataFrame
            Factor returns
        """
        assert len(factor_return_indices.shape) == 1
        assert len(factor_return_columns.shape) == 1
        

        # Transform the returns data to get the factor returns
        self.factor_returns_scores = self.pca.transform(returns)

        # Create a DataFrame for the factor returns
        factor_returns_df = pd.DataFrame(self.factor_returns_scores, index=factor_return_indices, columns=factor_return_columns)

        return factor_returns_df


    def plot_factor_returns(self):
        # Add a header to the rows
        self.rows.append(helper.html_header("Risk Model - Factor Returns")) 

        # Calculate factor returns and store them in risk_model
        self.risk_model['factor_returns'] = self.factor_returns(
            self.five_year_returns,
            self.five_year_returns.index,
            np.arange(self.num_factor_exposures)
        )

        # Generate a Plotly figure
        fig = go.Figure()
        # Calculate cumulative sum for each ticker
        cumulative_returns = self.risk_model['factor_returns'].cumsum()

        # Plot cumulative returns for each ticker (multi-line)
        for ticker in cumulative_returns.columns:
            fig.add_trace(go.Scatter(
                x=cumulative_returns.index,
                y=cumulative_returns[ticker],
                mode='lines',
                name=ticker,
                line=dict(width=1)  # Optional: to make lines thinner and more like the original plot
            ))

        # Add labels to the end of each line
        for ticker in cumulative_returns.columns:
            fig.add_annotation(
                x=cumulative_returns.index[-1],  # Position label at the last point
                y=cumulative_returns[ticker].iloc[-1],  # Last value for the ticker
                text=ticker,  # Ticker name as the label
                showarrow=False,  # Remove the arrow
                xanchor='left',  # Position text slightly to the right of the line
                yanchor='middle',
                font=dict(size=10)  # Optional: adjust font size
            )

        # Style the plot
        fig.update_layout(
            title='Cumulative Returns for Each Ticker Over Time',
            xaxis_title='Date',
            yaxis_title='Cumulative Returns',
            plot_bgcolor='white',  # Clean white background
            showlegend=False  # Turn off the legend to avoid clutter
        )
        # Append the image as HTML to rows
        self.rows.append(helper.html_plotter(fig))


#https://emergtex.atlassian.net/browse/AI4T-88
    def factor_cov_matrix(self, factor_returns, ann_factor):
        """
        Get the factor covariance matrix

        Parameters
        ----------
        factor_returns : DataFrame
            Factor returns
        ann_factor : int
            Annualization factor

        Returns
        -------
        factor_cov_matrix : 2 dimensional Ndarray
            Factor covariance matrix
        """
        
        # Calculate the covariance matrix of the factor returns
        cov_matrix = factor_returns.cov()

        # Annualize the covariance matrix
        annualized_cov_matrix = cov_matrix * ann_factor

        # Create a diagonal matrix with only the diagonal elements of the annualized covariance matrix
        diagonal_cov_matrix = np.diag(np.diag(annualized_cov_matrix))

        return diagonal_cov_matrix


    def print_factor_cov_matrix(self):
        self.rows.append(helper.html_header("Risk Model - Factor Covariance Matrix",1))

        self.ann_factor = 252
        self.risk_model['factor_cov_matrix'] = self.factor_cov_matrix(self.risk_model['factor_returns'], self.ann_factor)

        self.risk_model['factor_cov_matrix']

        
        
        self.rows.append(helper.html_table(self.risk_model['factor_cov_matrix'])) 


#https://emergtex.atlassian.net/browse/AI4T-89
    def idiosyncratic_var_matrix(self, returns, factor_returns, factor_betas):
        """
        Get the idiosyncratic variance matrix

        Parameters
        ----------
        returns : DataFrame
            Returns for each ticker and date
        factor_returns : DataFrame
            Factor returns
        factor_betas : DataFrame
            Factor betas
        ann_factor : int
            Annualization factor

        Returns
        -------
        idiosyncratic_var_matrix : DataFrame
            Idiosyncratic variance matrix
        """
        
        # Calculate common returns
        common_returns = factor_returns.dot(factor_betas.T)

        # Calculate idiosyncratic returns
        idiosyncratic_returns = returns - common_returns

        # Calculate variance of idiosyncratic returns
        idiosyncratic_var = idiosyncratic_returns.var()

        # Annualize the variance
        annualized_idiosyncratic_var = idiosyncratic_var * self.ann_factor

        # Create a diagonal matrix with the annualized idiosyncratic variances
        idiosyncratic_var_matrix = pd.DataFrame(np.diag(annualized_idiosyncratic_var), 
                                                index=returns.columns, 
                                                columns=returns.columns)

        return idiosyncratic_var_matrix 


    def print_idiosyncratic_var_matrix(self):
        self.rows.append(helper.html_header("Risk Model - Idiosyncratic Variance Matrix",1))

        self.risk_model['idiosyncratic_var_matrix'] = self.idiosyncratic_var_matrix(self.five_year_returns, self.risk_model['factor_returns'], self.risk_model['factor_betas'])

        self.risk_model['idiosyncratic_var_matrix']

        self.rows.append(helper.html_table_text(self.risk_model['idiosyncratic_var_matrix'])) 


    #https://emergtex.atlassian.net/browse/AI4T-90
    def idiosyncratic_var_vector(self, returns, idiosyncratic_var_matrix):
        """
        Get the idiosyncratic variance vector

        Parameters
        ----------
        returns : DataFrame
            Returns for each ticker and date
        idiosyncratic_var_matrix : DataFrame
            Idiosyncratic variance matrix

        Returns
        -------
        idiosyncratic_var_vector : DataFrame
            Idiosyncratic variance Vector
        """
        
        # Extract the diagonal elements from the idiosyncratic variance matrix
        idiosyncratic_var_values = np.diag(idiosyncratic_var_matrix)

        # Create a DataFrame for the idiosyncratic variance vector with the correct column name
        idiosyncratic_var_vector = pd.DataFrame(idiosyncratic_var_values, index=returns.columns, columns=[0])

        return idiosyncratic_var_vector


    def print_idiosyncratic_var_vector(self):
        self.rows.append(helper.html_header("Risk Model - Idiosyncratic Variance Vector",1))

        self.risk_model['idiosyncratic_var_vector'] = self.idiosyncratic_var_vector(self.five_year_returns, self.risk_model['idiosyncratic_var_matrix'])

        self.risk_model['idiosyncratic_var_vector']

        self.rows.append(helper.html_table_text(self.risk_model['idiosyncratic_var_vector'])) 


#https://emergtex.atlassian.net/browse/AI4T-91
    """
    Using the data we calculated in the risk model, implement `predict_portfolio_risk` to predict the portfolio risk using the formula $ \sqrt{X^{T}(BFB^{T} + S)X} $ where:
    - $ X $ is the portfolio weights
    - $ B $ is the factor betas
    - $ F $ is the factor covariance matrix
    - $ S $ is the idiosyncratic variance matrix
    """
    def predict_portfolio_risk(self, factor_betas, factor_cov_matrix, idiosyncratic_var_matrix, weights):
        """
        Get the predicted portfolio risk
        
        Formula for predicted portfolio risk is sqrt(X.T(BFB.T + S)X) where:
        X is the portfolio weights
        B is the factor betas
        F is the factor covariance matrix
        S is the idiosyncratic variance matrix

        Parameters
        ----------
        factor_betas : DataFrame
            Factor betas
        factor_cov_matrix : 2 dimensional Ndarray
            Factor covariance matrix
        idiosyncratic_var_matrix : DataFrame
            Idiosyncratic variance matrix
        weights : DataFrame
            Portfolio weights

        Returns
        -------
        predicted_portfolio_risk : float
            Predicted portfolio risk
        """
        assert len(factor_cov_matrix.shape) == 2
        
        # Ensure factor_cov_matrix is a NumPy array for matrix operations
        if not isinstance(factor_cov_matrix, np.ndarray):
            factor_cov_matrix = np.array(factor_cov_matrix)

        # Calculate BFB.T
        BFBT = np.dot(np.dot(factor_betas, factor_cov_matrix), factor_betas.T)

        # Calculate BFB.T + S
        total_variance_matrix = BFBT + idiosyncratic_var_matrix

        # Calculate portfolio risk
        portfolio_risk_squared = np.dot(np.dot(weights.T, total_variance_matrix), weights)
        portfolio_risk = np.sqrt(portfolio_risk_squared)

        # Assuming portfolio_risk is a 1x1 matrix or DataFrame, extract the value
        return portfolio_risk.iloc[0, 0] if isinstance(portfolio_risk, pd.DataFrame) else portfolio_risk.item()


    def print_predict_portfolio_risk(self):
        self.rows.append(helper.html_header("Risk Model - Predict Portfolio Risk",1))

        all_weights = pd.DataFrame(np.repeat(1/len(self.universe_tickers), len(self.universe_tickers)), self.universe_tickers)
        

        self.rows.append(helper.html_text(self.predict_portfolio_risk(
            self.risk_model['factor_betas'],
            self.risk_model['factor_cov_matrix'],
            self.risk_model['idiosyncratic_var_matrix'],
            all_weights))) 


    #https://emergtex.atlassian.net/browse/AI4T-92
    '''
    # Create Alpha Factors
    With the profile risk calculated, it's time to start working on the alpha factors. In this project, we'll create the following factors:
    - Momentum 1 Year Factor
    - Mean Reversion 5 Day Sector Neutral Factor
    - Mean Reversion 5 Day Sector Neutral Smoothed Factor
    - Overnight Sentiment Factor
    - Overnight Sentiment Smoothed Factor

    ## Momentum 1 Year Factor
    Each factor will have a hypothesis that goes with it. For this factor, it is "Higher past 12-month (252 days) returns are proportional to future return." Using that hypothesis, we've generated this code:

    '''
    def momentum_1yr(self, window_length, universe, sector):
        return Returns(window_length=window_length, mask=universe) \
            .demean(groupby=sector) \
            .rank() \
            .zscore()


    def mean_reversion_5day_sector_neutral(self, window_length, universe, sector):
        """
        Generate the mean reversion 5 day sector neutral factor

        Parameters
        ----------
        window_length : int
            Returns window length
        universe : Zipline Filter
            Universe of stocks filter
        sector : Zipline Classifier
            Sector classifier

        Returns
        -------
        factor : Zipline Factor
            Mean reversion 5 day sector neutral factor
        """
        # Calculate 5-day returns for stocks in the universe
        returns = Returns(window_length=window_length, mask=universe)
        
        # Demean returns by sector
        demeaned_returns = returns.demean(groupby=sector)

        # Invert ranks (so lower returns get higher ranks) and z-score
        return -demeaned_returns.rank().zscore()
    

    def print_mean_reversion_5day_sector_neutral(self):
        # self.rows.append(helper.html_header("Alpha Factors - Mean Reversion 5Day Sector Neutral",1))

        self.factor_start_date = self.universe_end_date - pd.DateOffset(years=2, days=2)
        self.sector = alfa_helper.Sector()
        window_length = 5

        pipeline = Pipeline(screen=self.universe, domain=US_EQUITIES)
        pipeline.add(
            self.mean_reversion_5day_sector_neutral(window_length, self.universe, self.sector),
            'Mean_Reversion_5Day_Sector_Neutral')

        # Run the pipeline
        results = self.engine.run_pipeline(pipeline, self.factor_start_date, self.universe_end_date)

        # self.rows.append(helper.html_table_text(results)) 

    def mean_reversion_5day_sector_neutral_smoothed(self, window_length, universe, sector):
        """
        Generate the mean reversion 5 day sector neutral smoothed factor

        Parameters
        ----------
        window_length : int
            Returns window length
        universe : Zipline Filter
            Universe of stocks filter
        sector : Zipline Classifier
            Sector classifier

        Returns
        -------
        factor : Zipline Factor
            Mean reversion 5 day sector neutral smoothed factor
        """
        
        # Get the mean reversion 5 day sector neutral factor
        mean_rev_factor = self.mean_reversion_5day_sector_neutral(window_length, universe, sector)

        # Smooth the factor using a simple moving average with the same window length
        smoothed_factor = SimpleMovingAverage(inputs=[mean_rev_factor], window_length=window_length)

        # Rank and z-score the smoothed factor
        return smoothed_factor.rank().zscore()


    def print_Mean_Reversion_5Day_Sector_Neutral_Smoothed(self):
        # self.rows.append(helper.html_header("Alpha Factors - Mean Reversion 5Day Sector Neutral Smoothed",1))

        pipeline = Pipeline(screen=self.universe, domain=US_EQUITIES)
        pipeline.add(
            self.mean_reversion_5day_sector_neutral_smoothed(5, self.universe, self.sector),
            'Mean_Reversion_5Day_Sector_Neutral_Smoothed')
        results = self.engine.run_pipeline(pipeline, self.factor_start_date, self.universe_end_date)
        # self.rows.append(helper.html_table_text(results)) 

        
    def overnight_sentiment(self, cto_window_length, trail_overnight_returns_window_length, universe):
        cto_out = CTO(mask=universe, window_length=cto_window_length)
        return TrailingOvernightReturns(inputs=[cto_out], window_length=trail_overnight_returns_window_length) \
            .rank() \
            .zscore()

    def overnight_sentiment_smoothed(self, cto_window_length, trail_overnight_returns_window_length, universe):
        unsmoothed_factor = self.overnight_sentiment(cto_window_length, trail_overnight_returns_window_length, universe)
        return SimpleMovingAverage(inputs=[unsmoothed_factor], window_length=trail_overnight_returns_window_length) \
            .rank() \
            .zscore()


    def print_alpha_factors(self):
        self.rows.append(helper.html_header("Alpha Factors",1))

        universe = AverageDollarVolume(window_length=120).top(500)
        sector = alfa_helper.Sector()

        pipeline = Pipeline(screen=universe)
        pipeline.add(
            self.momentum_1yr(252, universe, sector),
            'Momentum_1YR')
        pipeline.add(
            self.mean_reversion_5day_sector_neutral(5, universe, sector),
            'Mean_Reversion_5Day_Sector_Neutral')
        pipeline.add(
            self.mean_reversion_5day_sector_neutral_smoothed(5, universe, sector),
            'Mean_Reversion_5Day_Sector_Neutral_Smoothed')
        pipeline.add(
            self.overnight_sentiment(2, 5, universe),
            'Overnight_Sentiment')
        pipeline.add(
            self.overnight_sentiment_smoothed(2, 5, universe),
            'Overnight_Sentiment_Smoothed')
        self.all_factors = self.engine.run_pipeline(pipeline, self.factor_start_date, self.universe_end_date)

        # all_factors.head()
        self.rows.append(helper.html_table_text(self.all_factors)) 


#https://emergtex.atlassian.net/browse/AI4T-93
    def get_pricing_data(self):
        self.assets = self.all_factors.index.levels[1].values.tolist()
        self.pricing = self.get_pricing(
            # self.data_portal,
            # self.trading_calendar,
            self.assets,
            self.factor_start_date,
            self.universe_end_date)


    def format_alpha_factors_and_pricing_for_alphalens(self):
        log_messages = []

        self.get_pricing_data()


        self.clean_factor_data = {}
        # self.pricing.reset_index().to_csv("pricing.csv", index=False)

        for factor_name, factor_data in self.all_factors.items():
            # Ensure data is a DataFrame and reset the index for clarity
            if isinstance(factor_data, pd.DataFrame):
                factor_data.reset_index().to_csv(f'debug\{factor_name[:30]}_data.csv', index=False)
            elif isinstance(factor_data, pd.Series):
                # Convert Series to DataFrame and set proper MultiIndex names
                factor_data = factor_data.to_frame(name=factor_name)
                factor_data.index.names = ['date', 'asset']
                # factor_data.reset_index().to_csv(f'{factor_name[:30]}_data.csv', index=False)
            else:
                print(f"Warning: Data for factor {factor_name} is not in DataFrame format. It is of type {type(factor_data).__name__}. Skipping.")

            try:
                factor_data = factor_data.reset_index()
                factor_data.set_index(['date', 'asset'], inplace=True)

                factor_data = factor_data.sort_index()
                if factor_data.index.duplicated().any():
                    print("Duplicated index entries found. Cleaning up.")
                    factor_data = factor_data[~factor_data.index.duplicated()]


                #Ensure that the dates in factor_data and pricing match
                factor_dates = factor_data.index.get_level_values('date').unique()
                pricing_dates = self.pricing.index.unique()

                missing_dates = factor_dates.difference(pricing_dates)
                if not missing_dates.empty:
                    print(f"Dates in factor_data not present in pricing: {missing_dates}")

                #Ensure that the assets in factor_data and pricing match
                factor_assets = factor_data.index.get_level_values('asset').unique()
                pricing_assets = self.pricing.columns.unique()

                missing_assets = factor_assets.difference(pricing_assets)
                if not missing_assets.empty:
                    print(f"Assets in factor_data not present in pricing: {missing_assets}")

                #Ensure pricing contains only the relevant dates and assets
                common_dates = factor_dates.intersection(pricing_dates)
                common_assets = factor_assets.intersection(pricing_assets)

                pricing_filtered = self.pricing.loc[common_dates, common_assets]

                #Ensure factor_data is reindexed to match pricing_filtered
                factor_data_aligned = factor_data.reindex(
                    pd.MultiIndex.from_product(
                        [common_dates, common_assets],
                        names=['date', 'asset']
                    )
                )



                clean_factor = al.utils.get_clean_factor_and_forward_returns(
                    factor=factor_data,
                    prices=self.pricing,
                    periods=[1]
                )
                self.clean_factor_data[factor_name] = clean_factor
                # Capture Alphalens logs
                log_message = (
                    f"Dropped {clean_factor.attrs['dropped_percent']}% entries from factor data: "
                    f"{clean_factor.attrs['dropped_percent']}% in forward returns computation and "
                    f"{clean_factor.attrs['dropped_bin_percent']}% in binning phase (set max_loss=0 to see potentially suppressed Exceptions).\n"
                    f"max_loss is {clean_factor.attrs['max_loss']}%, not exceeded: OK!"
                )
                log_messages.append(log_message)
            except Exception as e:
                log_message = f"Error processing factor {factor_name}: {e}"
                log_messages.append(log_message)

        # Save the log messages to a text file
        with open("factor_processing_log.txt", "w") as file:
            for message in log_messages:
                file.write(message + "\n")


        self.unixt_factor_data = {
            factor: factor_data.set_index(pd.MultiIndex.from_tuples(
                [(x.timestamp(), y) for x, y in factor_data.index.values],
                names=['date', 'asset']))
            for factor, factor_data in self.clean_factor_data.items()}


    def plot_quantile_analysis_factor_returns(self):
        # Add a header to the rows
        self.rows.append(helper.html_header("Quantile Analysis - Factor Returns"))

        # Initialize the DataFrame for storing factor returns
        self.ls_factor_returns = pd.DataFrame()

        # Calculate factor returns and store them in ls_factor_returns
        for factor_name, factor_data in self.clean_factor_data.items():
            index_names = factor_data.index.names

            # Rename the second 'date' level if it exists
            if index_names.count('date') > 1:
                new_index_names = [f'date_{i}' if name == 'date' else name for i, name in enumerate(index_names)]
                factor_data.index.set_names(new_index_names, inplace=True)
            
            try:
                factor_returns = al.performance.factor_returns(factor_data).iloc[:, 0]
                self.ls_factor_returns[factor_name] = factor_returns

                # Print factor returns for debugging
                print(f"Factor: {factor_name}")
                print(factor_returns.head())

            except Exception as e:
                print(f"Error processing factor {factor_name}: {e}")
                continue

        # Compute cumulative returns
        cumulative_returns = (1 + self.ls_factor_returns).cumprod()


        # Generate a Plotly figure
        fig = go.Figure()

        # Plot cumulative returns for each factor (multi-line)
        for factor_name in cumulative_returns.columns:
            fig.add_trace(go.Scatter(
                x=cumulative_returns.index,
                y=cumulative_returns[factor_name],
                mode='lines',
                name=factor_name,
                line=dict(width=1)  # Optional: make lines thinner
            ))

        # Add labels to the end of each line
        for factor_name in cumulative_returns.columns:
            fig.add_annotation(
                x=cumulative_returns.index[-1],  # Position label at the last point
                y=cumulative_returns[factor_name].iloc[-1],  # Last value for the factor
                text=factor_name,  # Factor name as the label
                showarrow=False,  # Remove the arrow
                xanchor='left',  # Position text slightly to the right of the line
                yanchor='middle',
                font=dict(size=10)  # Optional: adjust font size
            )

        # Style the plot
        fig.update_layout(
            title='Cumulative Returns for Each Factor Over Time',
            xaxis_title='Date',
            yaxis_title='Cumulative Returns',
            plot_bgcolor='white',  # Clean white background
            showlegend=False  # Turn off the legend to avoid clutter
        )

        # Append the image as HTML to rows
        self.rows.append(helper.html_plotter(fig))

    def plot_bias_points_per_day_per_quantile(self):
        self.rows.append(helper.html_header("Bias Points per Day per Quantile"))

        qr_factor_returns = pd.DataFrame()

        # Calculate the mean return by quantile for each factor
        for factor_name, factor_data in self.unixt_factor_data.items():
            qr_factor_returns[factor_name] = al.performance.mean_return_by_quantile(factor_data)[0].iloc[:, 0]

        # Create a subplot figure
        num_factors = len(qr_factor_returns.columns)
        rows = (num_factors // 2) + (num_factors % 2)
        
        fig = make_subplots(
            rows=rows, cols=2, 
            subplot_titles=qr_factor_returns.columns.tolist(),
            vertical_spacing=0.1, horizontal_spacing=0.1
        )

        # Plot each factor in a separate subplot
        for idx, factor in enumerate(qr_factor_returns.columns):
            row = (idx // 2) + 1
            col = (idx % 2) + 1

            fig.add_trace(
                go.Bar(
                    x=qr_factor_returns.index,
                    y=10000 * qr_factor_returns[factor],
                    name=factor
                ),
                row=row, col=col
            )

        fig.update_layout(
            autosize=True,  # Automatically adjust the chart size
            height=800,     # Increase the height for better clarity
            # title_text="Bias Points per Day per Quantile",
            showlegend=False,
            plot_bgcolor='white',
            grid=dict(rows=4, columns=2, pattern='independent'),  # Adjust the grid layout for clarity
            margin=dict(l=40, r=40, t=40, b=40),  # Add margins for a cleaner look
        )

        self.rows.append(helper.html_plotter(fig))


    def plot_factor_rank_autocorrelation(self):
        self.rows.append(helper.html_header("Turnover Analysis"))

        ls_FRA = pd.DataFrame()

        for factor_name, factor_data in self.unixt_factor_data.items():
            # Debug and save initial state
            factor_data.reset_index().to_csv(f"debug\{factor_name}_initial_factor_data.csv", index=False)
            
            # Ensure 'date' is correctly converted from Unix timestamp if applicable
            if not isinstance(factor_data.index.get_level_values('date'), pd.DatetimeIndex):
                try:
                    # Convert Unix timestamps to datetime
                    factor_data.index = factor_data.index.set_levels(
                        pd.to_datetime(factor_data.index.levels[0], unit='s'),
                        level=0
                    )
                except Exception as e:
                    print(f"Error converting 'date' for factor {factor_name}: {e}")
            
            # Save the state after conversion for comparison
            factor_data.reset_index().to_csv(f"debug\{factor_name}_after_datetimeindex_conversion.csv", index=False)
            
            # Debug and proceed with further logic
            try:
                ls_FRA[factor_name] = al.performance.factor_rank_autocorrelation(factor_data)
            except Exception as e:
                print(f"Error processing factor {factor_name}: {e}")


        # Save ls_FRA for debugging
        ls_FRA.to_csv("debug\ls_FRA.csv", index=True)

        # Create a Plotly figure
        fig = go.Figure()

        # Add a line plot for each factor
        for factor_name in ls_FRA.columns:
            fig.add_trace(go.Scatter(
                x=ls_FRA.index,
                y=ls_FRA[factor_name],
                mode='lines',
                name=factor_name
            ))

        # Update the layout for better visualization
        fig.update_layout(
            title="Factor Rank Autocorrelation",
            xaxis_title="Date",
            yaxis_title="Autocorrelation",
            plot_bgcolor='white',
            showlegend=True
        )

        # Append the plot to rows
        self.rows.append(helper.html_plotter(fig))


    def sharpe_ratio(self, factor_returns, annualization_factor):
        """
        Get the sharpe ratio for each factor for the entire period

        Parameters
        ----------
        factor_returns : DataFrame
            Factor returns for each factor and date
        annualization_factor: float
            Annualization Factor

        Returns
        -------
        sharpe_ratio : Pandas Series of floats
            Sharpe ratio
        """
        
        # Calculate mean return for each factor
        mean_returns = factor_returns.mean()

        # Calculate standard deviation of returns for each factor
        std_dev_returns = factor_returns.std()

        # Calculate Sharpe ratio for each factor
        sharpe_ratio = (mean_returns / std_dev_returns) * annualization_factor

        return sharpe_ratio

    def print_sharp_ratio_of_the_alphas(self):
        self.rows.append(helper.html_header("Sharpe Ratio of the Alphas", 1))

        daily_annualization_factor = np.sqrt(252)
        sharpe_ratio_output = self.sharpe_ratio(self.ls_factor_returns, daily_annualization_factor).round(2)

        # Convert the Series to a DataFrame for HTML display
        sharpe_ratio_output_df = sharpe_ratio_output.to_frame(name="Sharpe Ratio")
        
        self.rows.append(helper.html_table_text(sharpe_ratio_output_df))

    def print_the_combined_alpha_vector(self):
        self.rows.append(helper.html_header("The Combined Alpha Vector", 1))

        selected_factors = self.all_factors.columns[[1, 2, 4]]
        # print('Selected Factors: {}'.format(', '.join(selected_factors)))

        self.all_factors['alpha_vector'] = self.all_factors[selected_factors].mean(axis=1)
        alphas =self.all_factors[['alpha_vector']]
        self.alpha_vector = alphas.loc[self.all_factors.index.get_level_values(0)[-1]]
        # alpha_vector.head()
        self.rows.append(helper.html_table_text(self.alpha_vector))


    # ------------------------------------------------------------------------------------------------------------- #

    #https://emergtex.atlassian.net/browse/AI4T-99

    '''
    # Optimal Portfolio Constrained by Risk Model
    You have an alpha model and a risk model. 
    Let's find a portfolio that trades as close as possible to the alpha model but limiting risk as measured by the risk model. 
    You'll be building thie optimizer for this portfolio. 
    To help you out. we have provided you with an abstract class called `AbstractOptimalHoldings`.
    '''

    def plot_optimal_holdings_portfolio_percent_holdings_by_stock(self):
        self.rows.append(helper.html_header("Optimal Holdings - Portfolio % Holdings by Stock", 1))

        # Calculate optimal weights
        self.optimal_weights = OptimalHoldings().find(self.alpha_vector, self.risk_model['factor_betas'], 
                                                self.risk_model['factor_cov_matrix'], 
                                                self.risk_model['idiosyncratic_var_vector'])

        # Create a figure and axes for the bar plot
        fig, ax = plt.subplots()
        self.optimal_weights.plot.bar(ax=ax, legend=None, title='Portfolio % Holdings by Stock')

        # Hide the x-axis
        ax.get_xaxis().set_visible(False)
        

        # Convert Matplotlib figure to HTML for embedding
        buffer = BytesIO()
        fig.savefig(buffer, format="png")
        buffer.seek(0)
        image_png = buffer.getvalue()
        buffer.close()

        # Encode the image as base64
        image_base64 = base64.b64encode(image_png).decode("utf-8")
        # Append the plot to rows
        self.rows.append(helper.html_image(image_base64))


    def plot_optimal_holdings_portfolio_net_factor_exposure(self):
        # Add header for the plot
        self.rows.append(helper.html_header("Optimal Holdings - Portfolio Net Factor Exposures", 1))

        # Calculate factor exposures
        factor_exposures = alfa_helper.get_factor_exposures(self.risk_model['factor_betas'], self.optimal_weights)

        # Create a figure and axes for the bar plot
        fig, ax = plt.subplots()
        factor_exposures.plot.bar(ax=ax, title='Portfolio Net Factor Exposures', legend=False)

        # Convert Matplotlib figure to HTML for embedding
        buffer = BytesIO()
        fig.savefig(buffer, format="png")
        buffer.seek(0)
        image_png = buffer.getvalue()
        buffer.close()

        # Encode the image as base64
        image_base64 = base64.b64encode(image_png).decode("utf-8")
        
        # Append the plot to rows
        self.rows.append(helper.html_image(image_base64))



    #https://emergtex.atlassian.net/browse/AI4T-100


    def plot_optimal_holdings_regualization_portfolio_percent_holdings_by_stock(self):
        self.rows.append(helper.html_header("Optimal Holdings Regualization - Portfolio % Holdings by Stock", 1))

        # Calculate optimal weights with regularization
        self.optimal_weights = OptimalHoldingsRegualization(lambda_reg=5.0).find(
            self.alpha_vector, 
            self.risk_model['factor_betas'], 
            self.risk_model['factor_cov_matrix'], 
            self.risk_model['idiosyncratic_var_vector']
        )

        # Create a figure and axes for the bar plot
        fig, ax = plt.subplots()
        self.optimal_weights.plot.bar(ax=ax, legend=None, title='Portfolio % Holdings by Stock')

        # Hide the x-axis
        ax.get_xaxis().set_visible(False)

        # Convert Matplotlib figure to HTML for embedding
        buffer = BytesIO()
        fig.savefig(buffer, format="png")
        buffer.seek(0)
        image_png = buffer.getvalue()
        buffer.close()

        # Encode the image as base64
        image_base64 = base64.b64encode(image_png).decode("utf-8")
        
        # Append the plot to rows
        self.rows.append(helper.html_image(image_base64))


    def plot_optimal_holdings_regualization_portfolio_net_factor_exposure(self):
        # Add header for the plot
        self.rows.append(helper.html_header("Optimal Holdings Regualization - Portfolio Net Factor Exposures", 1))

        # Calculate optimal weights with regularization
        optimal_weights_1 = OptimalHoldingsRegualization(lambda_reg=5.0).find(
            self.alpha_vector, 
            self.risk_model['factor_betas'], 
            self.risk_model['factor_cov_matrix'], 
            self.risk_model['idiosyncratic_var_vector']
        )

        # Calculate factor exposures using the updated optimal weights
        factor_exposures = alfa_helper.get_factor_exposures(self.risk_model['factor_betas'], optimal_weights_1)

        # Create a figure and axes for the bar plot
        fig, ax = plt.subplots()
        factor_exposures.plot.bar(ax=ax, title='Portfolio Net Factor Exposures', legend=False)

        # Convert Matplotlib figure to HTML for embedding
        buffer = BytesIO()
        fig.savefig(buffer, format="png")
        buffer.seek(0)
        image_png = buffer.getvalue()
        buffer.close()

        # Encode the image as base64
        image_base64 = base64.b64encode(image_png).decode("utf-8")
        
        # Append the plot to rows
        self.rows.append(helper.html_image(image_base64))

    #https://emergtex.atlassian.net/browse/AI4T-101
    '''
    Another common formulation is to take a predefined target weighting, $x^*$ (e.g., a quantile portfolio), and solve to get as close to that portfolio while respecting portfolio-level constraints. 
    For this next class, `OptimalHoldingsStrictFactor`, you'll implement the `_get_obj` function to minimize on on $ \|x - x^*\|_2 $, where $ x $ is the portfolio weights  $ x^* $ is the target weighting.
    '''
    def plot_optimal_holdings_strict_factor_portfolio_percent_holdings_by_stock(self):
        self.rows.append(helper.html_header("Strict Factor Constraints - Portfolio % Holdings by Stock", 1))

        # Calculate optimal weights with strict factor constraints
        optimal_weights_2 = OptimalHoldingsStrictFactor(
            weights_max=0.02,
            weights_min=-0.02,
            risk_cap=0.0015,
            factor_max=0.015,
            factor_min=-0.015
        ).find(
            self.alpha_vector, 
            self.risk_model['factor_betas'], 
            self.risk_model['factor_cov_matrix'], 
            self.risk_model['idiosyncratic_var_vector']
        )

        # Create a figure and axes for the bar plot
        fig, ax = plt.subplots()
        optimal_weights_2.plot.bar(ax=ax, legend=None, title='Portfolio % Holdings by Stock')

        # Hide the x-axis
        ax.get_xaxis().set_visible(False)

        # Convert Matplotlib figure to HTML for embedding
        buffer = BytesIO()
        fig.savefig(buffer, format="png")
        buffer.seek(0)
        image_png = buffer.getvalue()
        buffer.close()

        # Encode the image as base64
        image_base64 = base64.b64encode(image_png).decode("utf-8")
        
        # Append the plot to rows
        self.rows.append(helper.html_image(image_base64))

    def plot_optimal_holdings_strict_factor_portfolio_net_factor_exposure(self):
        # Add header for the plot
        self.rows.append(helper.html_header("Strict Factor Constraints - Portfolio Net Factor Exposures", 1))

        # Calculate optimal weights with strict factor constraints
        optimal_weights_2 = OptimalHoldingsStrictFactor(
            weights_max=0.02,
            weights_min=-0.02,
            risk_cap=0.0015,
            factor_max=0.015,
            factor_min=-0.015
        ).find(
            self.alpha_vector, 
            self.risk_model['factor_betas'], 
            self.risk_model['factor_cov_matrix'], 
            self.risk_model['idiosyncratic_var_vector']
        )

        # Calculate factor exposures using the updated optimal weights
        factor_exposures = alfa_helper.get_factor_exposures(self.risk_model['factor_betas'], optimal_weights_2)

        # Create a figure and axes for the bar plot
        fig, ax = plt.subplots()
        factor_exposures.plot.bar(ax=ax, title='Portfolio Net Factor Exposures', legend=False)

        # Convert Matplotlib figure to HTML for embedding
        buffer = BytesIO()
        fig.savefig(buffer, format="png")
        buffer.seek(0)
        image_png = buffer.getvalue()
        buffer.close()

        # Encode the image as base64
        image_base64 = base64.b64encode(image_png).decode("utf-8")
        
        # Append the plot to rows
        self.rows.append(helper.html_image(image_base64))

    def run(self):
        self.print_5years_return()
        self.plot_pca()
        self.print_factor_betas()
        self.plot_factor_returns()
        self.print_factor_cov_matrix()
        self.print_idiosyncratic_var_matrix()
        self.print_idiosyncratic_var_vector()
        self.print_predict_portfolio_risk()
        self.print_mean_reversion_5day_sector_neutral()
        self.print_Mean_Reversion_5Day_Sector_Neutral_Smoothed()
        self.print_alpha_factors()
        self.format_alpha_factors_and_pricing_for_alphalens()
        self.plot_quantile_analysis_factor_returns()
        self.plot_bias_points_per_day_per_quantile()
        self.plot_factor_rank_autocorrelation()
        self.print_sharp_ratio_of_the_alphas()
        self.print_the_combined_alpha_vector()
        self.plot_optimal_holdings_portfolio_percent_holdings_by_stock()
        self.plot_optimal_holdings_portfolio_net_factor_exposure()
        self.plot_optimal_holdings_regualization_portfolio_percent_holdings_by_stock()
        self.plot_optimal_holdings_regualization_portfolio_net_factor_exposure()
        self.plot_optimal_holdings_strict_factor_portfolio_percent_holdings_by_stock()
        self.plot_optimal_holdings_strict_factor_portfolio_net_factor_exposure()

        return self.rows




class CTO(Returns):
    """
    Computes the overnight return, per hypothesis from
    https://papers.ssrn.com/sol3/papers.cfm?abstract_id=2554010
    """
    inputs = [USEquityPricing.open, USEquityPricing.close]
    
    def compute(self, today, assets, out, opens, closes):
        """
        The opens and closes matrix is 2 rows x N assets, with the most recent at the bottom.
        As such, opens[-1] is the most recent open, and closes[0] is the earlier close
        """
        out[:] = (opens[-1] - closes[0]) / closes[0]

    
class TrailingOvernightReturns(Returns):
    """
    Sum of trailing 1m O/N returns
    """
    window_safe = True
    
    def compute(self, today, asset_ids, out, cto):
        out[:] = np.nansum(cto, axis=0)



class AbstractOptimalHoldings(ABC):    
    @abstractmethod
    def _get_obj(self, weights, alpha_vector):
        """
        Get the objective function

        Parameters
        ----------
        weights : CVXPY Variable
            Portfolio weights
        alpha_vector : DataFrame
            Alpha vector

        Returns
        -------
        objective : CVXPY Objective
            Objective function
        """
        
        raise NotImplementedError()
    
    @abstractmethod
    def _get_constraints(self, weights, factor_betas, risk):
        """
        Get the constraints

        Parameters
        ----------
        weights : CVXPY Variable
            Portfolio weights
        factor_betas : 2 dimensional Ndarray
            Factor betas
        risk: CVXPY Atom
            Predicted variance of the portfolio returns

        Returns
        -------
        constraints : List of CVXPY Constraint
            Constraints
        """
        
        raise NotImplementedError()
        
    def _get_risk(self, weights, factor_betas, alpha_vector_index, factor_cov_matrix, idiosyncratic_var_vector):
        f = factor_betas.loc[alpha_vector_index].values.T * weights
        X = factor_cov_matrix
        S = np.diag(idiosyncratic_var_vector.loc[alpha_vector_index].values.flatten())

        return cvx.quad_form(f, X) + cvx.quad_form(weights, S)
    
    def find(self, alpha_vector, factor_betas, factor_cov_matrix, idiosyncratic_var_vector):
        weights = cvx.Variable(len(alpha_vector))
        risk = self._get_risk(weights, factor_betas, alpha_vector.index, factor_cov_matrix, idiosyncratic_var_vector)
        
        obj = self._get_obj(weights, alpha_vector)
        constraints = self._get_constraints(weights, factor_betas.loc[alpha_vector.index].values, risk)
        
        prob = cvx.Problem(obj, constraints)
        prob.solve(max_iters=500)

        optimal_weights = np.asarray(weights.value).flatten()
        
        return pd.DataFrame(data=optimal_weights, index=alpha_vector.index)



class OptimalHoldings(AbstractOptimalHoldings):
    def _get_obj(self, weights, alpha_vector):
        """
        Get the objective function

        Parameters
        ----------
        weights : CVXPY Variable
            Portfolio weights
        alpha_vector : DataFrame
            Alpha vector

        Returns
        -------
        objective : CVXPY Objective
            Objective function
        """
        assert(len(alpha_vector.columns) == 1)

        # Maximize alpha^T * x
        objective = cp.Maximize(alpha_vector.values.T @ weights)
        return objective
    
    def _get_constraints(self, weights, factor_betas, risk):
        """
        Get the constraints

        Parameters
        ----------
        weights : CVXPY Variable
            Portfolio weights
        factor_betas : 2 dimensional Ndarray
            Factor betas
        risk: CVXPY Atom
            Predicted variance of the portfolio returns

        Returns
        -------
        constraints : List of CVXPY Constraint
            Constraints
        """
        assert(len(factor_betas.shape) == 2)
        
        constraints = []

        # Risk cap constraint
        risk_cap_constraint = risk <= self.risk_cap**2
        print("Risk Cap Constraint:", risk_cap_constraint)
        constraints.append(risk_cap_constraint)

        # Max factor exposure constraint
        max_factor_exposure = factor_betas.T @ weights <= self.factor_max
        print("Max Factor Exposure Constraint:", max_factor_exposure)
        constraints.append(max_factor_exposure)

        # Min factor exposure constraint
        min_factor_exposure = factor_betas.T @ weights >= self.factor_min
        print("Min Factor Exposure Constraint:", min_factor_exposure)
        constraints.append(min_factor_exposure)

        # Market neutral constraint
        market_neutral = cp.sum(weights) == 0
        print("Market Neutral Constraint:", market_neutral)
        constraints.append(market_neutral)

        # Leverage constraint
        leverage_constraint = cp.norm(weights, 1) <= 1
        print("Leverage Constraint:", leverage_constraint)
        constraints.append(leverage_constraint)

        # Max weights constraint
        max_weights_constraint = weights <= self.weights_max
        print("Max Weights Constraint:", max_weights_constraint)
        constraints.append(max_weights_constraint)

        # Min weights constraint
        min_weights_constraint = weights >= self.weights_min
        print("Min Weights Constraint:", min_weights_constraint)
        constraints.append(min_weights_constraint)

        return constraints


    def __init__(self, risk_cap=0.05, factor_max=10.0, factor_min=-10.0, weights_max=0.55, weights_min=-0.55):
        self.risk_cap=risk_cap
        self.factor_max=factor_max
        self.factor_min=factor_min
        self.weights_max=weights_max
        self.weights_min=weights_min




class OptimalHoldingsRegualization(OptimalHoldings):
    def _get_obj(self, weights, alpha_vector):
        """
        Get the objective function

        Parameters
        ----------
        weights : CVXPY Variable
            Portfolio weights
        alpha_vector : DataFrame
            Alpha vector

        Returns
        -------
        objective : CVXPY Objective
            Objective function
        """
        assert(len(alpha_vector.columns) == 1)
        
       # Assuming alpha_vector is a DataFrame, we convert it to a 1D numpy array
        alpha_vector = alpha_vector.values.flatten()
        
        # Define lambda as a fixed value or as part of the optimization
        lambda_val = 1.0 # This should be a numerical value, not a cvx.Parameter
        
        # Define the objective function within CVXPY's framework
        # The sign depends on whether you're maximizing alpha or minimizing negative alpha
        objective = cvx.Minimize(-alpha_vector.T @ weights + lambda_val * cvx.norm(weights, 2))
        return objective






    def __init__(self, lambda_reg=0.5, risk_cap=0.05, factor_max=10.0, factor_min=-10.0, weights_max=0.55, weights_min=-0.55):
        self.lambda_reg = lambda_reg
        self.risk_cap=risk_cap
        self.factor_max=factor_max
        self.factor_min=factor_min
        self.weights_max=weights_max
        self.weights_min=weights_min



class OptimalHoldingsStrictFactor(OptimalHoldings):
    def _get_obj(self, weights, alpha_vector):
        """
        Get the objective function

        Parameters
        ----------
        weights : CVXPY Variable
            Portfolio weights
        alpha_vector : DataFrame
            Alpha vector

        Returns
        -------
        objective : CVXPY Objective
            Objective function
        """
        assert(len(alpha_vector.columns) == 1)
        
        # Normalize the alpha vector to derive target weights
        # This is a simple example where we assume that the target weights are proportional to the alpha values
        target_weights = alpha_vector / alpha_vector.sum()
        
        # Ensure that target_weights is a 1D numpy array
        target_weights = - target_weights.values.flatten()

        # Define the objective function to minimize the L2 norm of (weights - target_weights)
        objective = cvx.Minimize(cvx.norm(weights - target_weights, 2))
        return objective