
import pandas as pd

import os
import helper.alpha_research_helper as alfa_helper
import zipline
from zipline.data import bundles
from zipline.pipeline import Pipeline
from zipline.pipeline.factors import AverageDollarVolume
from zipline.utils.calendar_utils import get_calendar
from zipline.data.data_portal import DataPortal
import helper.main as helper 
import matplotlib
matplotlib.use('Agg')
import warnings
from zipline.pipeline.domain import US_EQUITIES

# Suppress the specific warning
warnings.filterwarnings("ignore", category=FutureWarning, message=".*the default behavior of `mode` typically preserves the axis.*")



class DataBundleExtract:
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
    def pipeline_engine(self, days=120, assets=500):        
        self.universe = AverageDollarVolume(window_length=days).top(assets) # Zipline Pipeline SCREEN / FACTOR to exclude unwanted data (top 500 assets each day for 120 days average dollor value of closing prices for each stock)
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
    


    def get_yearly_pricing(self, assets, start_date, end_date, field='adj_close', frequency='yearly'):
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
    