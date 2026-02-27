



import numpy as np
import pandas as pd
from helper.breakout_helper import BreakoutHelper
import helper.main as helper 


class Breakout_Strategy:

    def __init__(self, close, high, low, ticker):
        self.helper = BreakoutHelper()
        self.rows = []
        self.close = close

        # Ensure data is sorted by date for rolling window calculation
        self.high = high.sort_index(ascending=True)
        self.low = low.sort_index(ascending=True)
        self.ticker = ticker

        self.lookback_days = 50
        # self.window_size = self.lookback_days



    def get_high_lows_lookback(self):
        """
        Get the highs and lows in a lookback window.
        
        Parameters
        ----------
        high : DataFrame
            High price for each ticker and date
        low : DataFrame
            Low price for each ticker and date
        lookback_days : int
            The number of days to look back
        
        Returns
        -------
        lookback_high : DataFrame
            Lookback high price for each ticker and date
        lookback_low : DataFrame
            Lookback low price for each ticker and date
        """
        
        
        # Calculate rolling max and min without considering the current day
        self.lookback_high = self.high.shift(1).rolling(window=self.lookback_days, min_periods=1).max()
        self.lookback_low = self.low.shift(1).rolling(window=self.lookback_days, min_periods=1).min()
        
        # Manually insert NaN values for the initial days based on the lookback period
        self.lookback_high.iloc[:self.lookback_days] = None
        self.lookback_low.iloc[:self.lookback_days] = None
        
    
    def plot_high_low_lookbacks(self):
        self.get_high_lows_lookback()
        self.rows.append(
            helper.html_plotter(
                self.helper.plot_high_low(
                self.close[self.ticker],
                self.lookback_high[self.ticker],
                self.lookback_low[self.ticker],
                'High and Low of {} Stock'.format(self.ticker))
        ))

    

    def get_long_short(self):
        """
        Generate the signals long, short, and do nothing.
        
        Parameters
        ----------
        close : DataFrame
            Close price for each ticker and date
        lookback_high : DataFrame
            Lookback high price for each ticker and date
        lookback_low : DataFrame
            Lookback low price for each ticker and date
        
        Returns
        -------
        long_short : DataFrame
            The long, short, and do nothing signals for each ticker and date
        """
        # Ensure the dataframes are aligned properly.
        # All DataFrames should have the same indices and columns.
        assert self.close.index.equals(self.lookback_high.index)
        assert self.close.index.equals(self.lookback_low.index)
        assert self.close.columns.equals(self.lookback_high.columns)
        assert self.close.columns.equals(self.lookback_low.columns)
        
        # Initialize an empty DataFrame for signals with the same index and columns as `close`
        long_short = pd.DataFrame(index=self.close.index, columns=self.close.columns)
        
        # Conditions to create signals
        long_condition = self.close > self.lookback_high  # 1 for long signal
        short_condition = self.close < self.lookback_low  # -1 for short signal
        
        # Assigning signals based on the conditions
        long_short[long_condition] = 1
        long_short[short_condition] = -1
        
        # Filling NaNs (or non-signals) with 0, representing "do nothing"
        long_short = long_short.fillna(0)
        return long_short
        
    
    def plot_long_short(self,):
        self.signal = self.get_long_short()
        self.rows.append(
            helper.html_plotter(
                self.helper.plot_signal(
                        self.close[self.ticker],
                        self.signal[self.ticker],
                        'Long and Short of {} Stock'.format(self.ticker))
            ))
    

    def clear_signals(self, signals, window_size):
        """
        Clear out signals in a Series of just long or short signals.
        
        Remove the number of signals down to 1 within the window size time period.
        
        Parameters
        ----------
        signals : Pandas Series
            The long, short, or do nothing signals
        window_size : int
            The number of days to have a single signal       
        
        Returns
        -------
        signals : Pandas Series
            Signals with the signals removed from the window size
        """
        # Start with buffer of window size
        # This handles the edge case of calculating past_signal in the beginning
        clean_signals = [0]*window_size
        
        for signal_i, current_signal in enumerate(signals):
            # Check if there was a signal in the past window_size of days
            has_past_signal = bool(sum(clean_signals[signal_i:signal_i+window_size]))
            # Use the current signal if there's no past signal, else 0/False
            clean_signals.append(not has_past_signal and current_signal)
            
        # Remove buffer
        clean_signals = clean_signals[window_size:]

        # Return the signals as a Series of Ints
        return pd.Series(np.array(clean_signals).astype(int), signals.index)


    def filter_signals(self, lookahead_days):
        """
        Filter out signals in a DataFrame.
        
        Parameters
        ----------
        signal : DataFrame
            The long, short, and do nothing signals for each ticker and date
        lookahead_days : int
            The number of days to look ahead
        
        Returns
        -------
        filtered_signal : DataFrame
            The filtered long, short, and do nothing signals for each ticker and date
        """
        # Initialize a DataFrame to store filtered signals, with the same index and columns as `signal`
        filtered_signal = pd.DataFrame(index=self.signal.index, columns=self.signal.columns)
        
        # Iterate through each column in the input signal DataFrame
        for ticker, col_data in self.signal.items():
            
            # Separate the long and short signals
            long_signals = col_data.where(col_data == 1, 0)
            short_signals = col_data.where(col_data == -1, 0).abs()
            
            # Use clear_signals to remove consecutive signals within the lookahead_days window
            clean_long_signals = self.clear_signals(long_signals,lookahead_days)
            clean_short_signals = self.clear_signals(short_signals,lookahead_days)
            
            # Combine the cleaned long and short signals back into a single Series
            # and assign it to the respective column in filtered_signal DataFrame
            # Note: We reapply the negative sign to the short signals
            filtered_signal[ticker] = clean_long_signals - clean_short_signals

        return filtered_signal
        
    
    def plot_filtered_signals(self,):
        self.signal_5 = self.filter_signals(5)
        self.signal_10 = self.filter_signals(10)
        self.signal_20 = self.filter_signals(20)
        for signal_data, signal_days in [(self.signal_5, 5), (self.signal_10, 10), (self.signal_20, 20)]:
            title = 'Long and Short of {} Stock with {} day signal window'.format(self.ticker, signal_days)
            self.rows.append(helper.html_plotter(
                self.helper.plot_signal(
                self.close[self.ticker],
                signal_data[self.ticker],
                title)   
            ))

    

    '''
    ## Lookahead Close Prices
    With the trading signal done, we can start working on evaluating how many days to short or long the stocks. 
    In this problem, implement `get_lookahead_prices` to get the close price days ahead in time. 
    You can get the number of days from the variable `lookahead_days`. We'll use the lookahead prices to calculate future returns in another problem.
    '''
    def get_lookahead_prices(self,lookahead_days):
        """
        Get the lookahead prices for `lookahead_days` number of days.
        
        Parameters
        ----------
        close : DataFrame
            Close price for each ticker and date
        lookahead_days : int
            The number of days to look ahead
        
        Returns
        -------
        lookahead_prices : DataFrame
            The lookahead prices for each ticker and date
        """
    # Ensure lookahead_days is non-negative
        if lookahead_days < 0:
            raise ValueError("lookahead_days must be non-negative")
        
        # Shift the close price data up by `lookahead_days`
        return self.close.shift(-lookahead_days)
        
    
    def plot_lookahead_prices(self,):
        self.lookahead_5 = self.get_lookahead_prices( 5)
        self.lookahead_10 = self.get_lookahead_prices(10)
        self.lookahead_20 = self.get_lookahead_prices(20)
        self.rows.append(helper.html_plotter(
            self.helper.plot_lookahead_prices(
                self.close[self.ticker].iloc[150:250],
                [
                    (self.lookahead_5[self.ticker].iloc[150:250], 5),
                    (self.lookahead_10[self.ticker].iloc[150:250], 10),
                    (self.lookahead_20[self.ticker].iloc[150:250], 20)],
                '5, 10, and 20 day Lookahead Prices for Slice of {} Stock'.format(self.ticker))
        ))
    
      
    def get_return_lookahead(self, lookahead_prices):
        """
        Calculate the log returns from the lookahead days to the signal day.
        
        Parameters
        ----------
        close : DataFrame
            Close price for each ticker and date
        lookahead_prices : DataFrame
            The lookahead prices for each ticker and date
        
        Returns
        -------
        lookahead_returns : DataFrame
            The lookahead log returns for each ticker and date
        """
        # Ensure the DataFrames are aligned properly
        assert self.close.index.equals(lookahead_prices.index)
        assert self.close.columns.equals(lookahead_prices.columns)
        
        # Calculate the log returns
        # log return = log(lookahead_price) - log(close_price)
        lookahead_returns = np.log(lookahead_prices) - np.log(self.close)
        
        return lookahead_returns
    
    def plot_return_lookahead(self):
        self.price_return_5 = self.get_return_lookahead(self.lookahead_5)
        self.price_return_10 = self.get_return_lookahead(self.lookahead_10)
        self.price_return_20 = self.get_return_lookahead(self.lookahead_20)
        self.rows.append(helper.html_plotter(
            self.helper.plot_price_returns(
                self.close[self.ticker].iloc[150:250],
                [
                    (self.price_return_5[self.ticker].iloc[150:250], 5),
                    (self.price_return_10[self.ticker].iloc[150:250], 10),
                    (self.price_return_20[self.ticker].iloc[150:250], 20)],
                '5, 10, and 20 day Lookahead Returns for Slice {} Stock'.format(self.ticker))
        ))


    def get_signal_return(self,signal, lookahead_returns):
        """
        Compute the signal returns.
        
        Parameters
        ----------
        signal : DataFrame
            The long, short, and do nothing signals for each ticker and date
        lookahead_returns : DataFrame
            The lookahead log returns for each ticker and date
        
        Returns
        -------
        signal_return : DataFrame
            Signal returns for each ticker and date
        """
        # Ensure the DataFrames are aligned properly
        assert signal.index.equals(lookahead_returns.index)
        assert signal.columns.equals(lookahead_returns.columns)
        
        # Multiply the signal by the lookahead returns
        signal_return = signal * lookahead_returns
        
        return signal_return
    
    def plot_signal_return(self,):
        title_string = '{} day LookaheadSignal Returns for {} Stock'
        self.signal_return_5 = self.get_signal_return(self.signal_5, self.price_return_5)
        self.signal_return_10 = self.get_signal_return(self.signal_10, self.price_return_10)
        self.signal_return_20 = self.get_signal_return(self.signal_20, self.price_return_20)
        self.rows.append(helper.html_plotter(
            self.helper.plot_signal_returns(self.close[self.ticker], 
                                            self.signal_return_5[self.ticker], 
                                            self.signal_5[self.ticker], 5, 
                                            title_string.format(5, self.ticker))                                     
            ))
        
        self.rows.append(helper.html_plotter(
            self.helper.plot_signal_returns(self.close[self.ticker], 
                                            self.signal_return_10[self.ticker], 
                                            self.signal_10[self.ticker], 10, 
                                            title_string.format(10, self.ticker))                                     
            ))
        
        self.rows.append(helper.html_plotter(
            self.helper.plot_signal_returns(self.close[self.ticker], 
                                            self.signal_return_20[self.ticker], 
                                            self.signal_20[self.ticker], 20, 
                                            title_string.format(20, self.ticker))                                     
            ))
        
    def plot_signal_histograms(self):
        self.rows.append(helper.html_plotter(
        self.helper.plot_signal_histograms(
            [self.signal_return_5, self.signal_return_10, self.signal_return_20],
            'Signal Return',
            ('5 Days', '10 Days', '20 Days'))
        ))

    def plot_signal_to_normal_histograms(self):
        self.rows.append(helper.html_plotter(

        self.helper.plot_signal_to_normal_histograms(
            [self.signal_return_5, self.signal_return_10, self.signal_return_20],
            'Signal to Normal Return',
            ('5 Days', '10 Days', '20 Days'))
        ))


    def run(self,):   

        self.plot_high_low_lookbacks()
        self.plot_long_short()
        self.plot_filtered_signals()
        self.plot_lookahead_prices()
        self.plot_return_lookahead()
        self.plot_signal_return()
        self.plot_signal_histograms()
        self.plot_signal_to_normal_histograms()

        return self.rows

