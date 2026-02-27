
### Load Packages
import pandas as pd
import numpy as np
import helper.main as helper 
from helper.momentum_helper import MomentumHelper
import project_tests
from scipy import stats


class MomentumTrading():

    def __init__(self) -> None:
         self.helper = MomentumHelper()


    def data_table(self, close):

        ### View Data
        # Run the cell below to see what the data looks like for `close`.
         
        return self.helper.print_dataframe(close)

    def plot_ticker(self, ticker, close):
         
        '''
        ### Stock Example
        Let's see what a single stock looks like from the closing prices. For this example and future display examples in this project, we'll use Apple's stock (AAPL). 
        If we tried to graph all the stocks, it would be too much information.
        '''        

        return self.helper.plot_stock(close[ticker], '{} Stock'.format(ticker))

    '''
    ## Resample Adjusted Prices

    The trading signal you'll develop in this project does not need to be based on daily prices, for instance, you can use month-end prices to perform trading once a month. 
    To do this, you must first resample the daily adjusted closing prices into monthly buckets, and select the last observation of each month.

    Implement the `resample_prices` to resample `close_prices` at the sampling frequency of `freq`.
    '''
    def resample_prices(self, close_prices, freq='M'):
        """
        Resample close prices for each ticker at specified frequency.
        
        Parameters
        ----------
        close_prices : DataFrame
            Close prices for each ticker and date
        freq : str
            What frequency to sample at
            For valid freq choices, see http://pandas.pydata.org/pandas-docs/stable/timeseries.html#offset-aliases
        
        Returns
        -------
        prices_resampled : DataFrame
            Resampled prices for each ticker and date
        """

        prices_resampled = close_prices.resample(freq).last()

        return prices_resampled
    
    def plot_resampled_prices(self, monthly_close, close, ticker):

        # project_tests.test_resample_prices(prices_resampled)

        '''
        ### View Data
        Let's apply this function to `close` and view the results.
        '''
        return self.helper.plot_resampled_prices(
            monthly_close.loc[:, ticker],
            close.loc[:, ticker],
            '{} Stock - Close Vs Monthly Close'.format(ticker))        
       
 

    '''
    ## Compute Log Returns

    Compute log returns ($R_t$) from prices ($P_t$) as your primary momentum indicator:

    $$R_t = log_e(P_t) - log_e(P_{t-1})$$

    Implement the `compute_log_returns` function below, such that it accepts a dataframe (like one returned by `resample_prices`), and produces a similar dataframe of log returns. Use Numpy's [log function](https://docs.scipy.org/doc/numpy/reference/generated/numpy.log.html) to help you calculate the log returns.
    '''
    def compute_log_returns(self, prices):
        """
        Compute log returns for each ticker.
        
        Parameters
        ----------
        prices : DataFrame
            Prices for each ticker and date
        
        Returns
        -------
        log_returns : DataFrame
            Log returns for each ticker and date
        """
        log_returns = np.log(prices) - np.log(prices.shift(1))
        return log_returns



    '''### View Data
    Using the same data returned from `resample_prices`, we'll generate the log returns.
    '''
    def plot_log_returns(self, monthly_close_returns, ticker):
        return self.helper.plot_returns(
                monthly_close_returns.loc[:, ticker],
                'Log Returns of {} Stock (Monthly)'.format(ticker))

    '''
    ## Shift Returns
    Implement the `shift_returns` function to shift the log returns to the previous or future returns in the time series. For example, the parameter `shift_n` is 2 and `returns` is the following:

    ```
                            Returns
                A         B         C         D
    2013-07-08     0.015     0.082     0.096     0.020     ...
    2013-07-09     0.037     0.095     0.027     0.063     ...
    2013-07-10     0.094     0.001     0.093     0.019     ...
    2013-07-11     0.092     0.057     0.069     0.087     ...
    ...            ...       ...       ...       ...
    ```

    the output of the `shift_returns` function would be:
    ```
                            Shift Returns
                A         B         C         D
    2013-07-08     NaN       NaN       NaN       NaN       ...
    2013-07-09     NaN       NaN       NaN       NaN       ...
    2013-07-10     0.015     0.082     0.096     0.020     ...
    2013-07-11     0.037     0.095     0.027     0.063     ...
    ...            ...       ...       ...       ...
    ```
    Using the same `returns` data as above, the `shift_returns` function should generate the following with `shift_n` as -2:
    ```
                            Shift Returns
                A         B         C         D
    2013-07-08     0.094     0.001     0.093     0.019     ...
    2013-07-09     0.092     0.057     0.069     0.087     ...
    ...            ...       ...       ...       ...       ...
    ...            ...       ...       ...       ...       ...
    ...            NaN       NaN       NaN       NaN       ...
    ...            NaN       NaN       NaN       NaN       ...
    ```
    _Note: The "..." represents data points we're not showing._
    '''

    def shift_returns(self, returns, shift_n):
        """
        Generate shifted returns
        
        Parameters
        ----------
        returns : DataFrame
            Returns for each ticker and date
        shift_n : int
            Number of periods to move, can be positive or negative
        
        Returns
        -------
        shifted_returns : DataFrame
            Shifted returns for each ticker and date
        """
        # TODO: Implement Function
        shifted_returns = returns.shift(shift_n)
        return shifted_returns


    '''
    ### View Data
    Let's get the previous month's and next month's returns.
    '''
    def plot_previous_returns(self,prev_returns, monthly_close_returns, ticker):
        return self.helper.plot_shifted_returns(
                prev_returns.loc[:, ticker],
                monthly_close_returns.loc[:, ticker],
                'Previous Returns of {} Stock'.format(ticker))

    def plot_lookahead_returns(self,lookahead_returns, monthly_close_returns, ticker):
        return self.helper.plot_shifted_returns(
                lookahead_returns.loc[:, ticker],
                monthly_close_returns.loc[:, ticker],
                'Lookahead Returns of {} Stock'.format(ticker))

    '''
    ## Generate Trading Signal

    A trading signal is a sequence of trading actions, or results that can be used to take trading actions.
      A common form is to produce a "long" and "short" portfolio of stocks on each date (e.g. end of each month, or whatever frequency you desire to trade at).
        This signal can be interpreted as rebalancing your portfolio on each of those dates, entering long ("buy") and short ("sell") positions as indicated.

    Here's a strategy that we will try:
    > For each month-end observation period, rank the stocks by _previous_ returns, from the highest to the lowest.
      Select the top performing stocks for the long portfolio, and the bottom performing stocks for the short portfolio.

    Implement the `get_top_n` function to get the top performing stock for each month. 
    Get the top performing stocks from `prev_returns` by assigning them a value of 1. 
    For all other stocks, give them a value of 0. For example, using the following `prev_returns`:

    ```
                                        Previous Returns
                A         B         C         D         E         F         G
    2013-07-08     0.015     0.082     0.096     0.020     0.075     0.043     0.074
    2013-07-09     0.037     0.095     0.027     0.063     0.024     0.086     0.025
    ...            ...       ...       ...       ...       ...       ...       ...
    ```

    The function `get_top_n` with `top_n` set to 3 should return the following:
    ```
                                        Previous Returns
                A         B         C         D         E         F         G
    2013-07-08     0         1         1         0         1         0         0
    2013-07-09     0         1         0         1         0         1         0
    ...            ...       ...       ...       ...       ...       ...       ...
    ```
    *Note: You may have to use Panda's [`DataFrame.iterrows`](https://pandas.pydata.org/pandas-docs/version/0.21/generated/pandas.DataFrame.iterrows.html) with [`Series.nlargest`](https://pandas.pydata.org/pandas-docs/version/0.21/generated/pandas.Series.nlargest.html) in order to implement the function. This is one of those cases where creating a vecorization solution is too difficult.*
    '''

    def get_top_n(self, prev_returns, top_n):
        """
        Select the top performing stocks
        
        Parameters
        ----------
        prev_returns : DataFrame
            Previous shifted returns for each ticker and date
        top_n : int
            The number of top performing stocks to get
        
        Returns
        -------
        top_stocks : DataFrame
            Top stocks for each ticker and date marked with a 1
        """
        
        top_stocks = pd.DataFrame(index=prev_returns.index, columns=prev_returns.columns)
        
        for index, row in prev_returns.iterrows():
            # Get the indices of the top performing stocks
            top_indices = row.nlargest(top_n).index
            
            # Set entire row to zeros and then set the top indices to 1
            top_stocks.loc[index] = 0
            top_stocks.loc[index, top_indices] = 1
        
        return top_stocks


    '''
    ### View Data
    We want to get the best performing and worst performing stocks. To get the best performing stocks, we'll use the `get_top_n` function. To get the worst performing stocks, we'll also use the `get_top_n` function. However, we pass in `-1*prev_returns` instead of just `prev_returns`. Multiplying by negative one will flip all the positive returns to negative and negative returns to positive. Thus, it will return the worst performing stocks.
    '''
    def print_top_long(self, df_long):
        return self.helper.print_top(df_long, 'Longed Stocks')

    def print_top_short(self, df_short):
        return  self.helper.print_top(df_short, 'Shorted Stocks')


    '''
    ## Projected Returns
    It's now time to check if your trading signal has the potential to become profitable!

    We'll start by computing the net returns this portfolio would return. 
    For simplicity, we'll assume every stock gets an equal dollar amount of investment. 
    This makes it easier to compute a portfolio's returns as the simple arithmetic average of the individual stock returns.

    Implement the `portfolio_returns` function to compute the expected portfolio returns. 
    Using `df_long` to indicate which stocks to long and `df_short` to indicate which stocks to short, calculate the returns using `lookahead_returns`. 
    To help with calculation, we've provided you with `n_stocks` as the number of stocks we're investing in a single period.
    '''
    def portfolio_returns(self, df_long, df_short, lookahead_returns, n_stocks):
        """
        Compute expected returns for the portfolio, assuming equal investment in each long/short stock.
        
        Parameters
        ----------
        df_long : DataFrame
            Top stocks for each ticker and date marked with a 1
        df_short : DataFrame
            Bottom stocks for each ticker and date marked with a 1
        lookahead_returns : DataFrame
            Lookahead returns for each ticker and date
        n_stocks: int
            The number number of stocks chosen for each month
        
        Returns
        -------
        portfolio_returns : DataFrame
            Expected portfolio returns for each ticker and date
        """
        
        # Calculate the returns for stocks that are long
        long_returns = df_long * lookahead_returns
        
        # Calculate the returns for stocks that are short
        short_returns = -1 * df_short * lookahead_returns
        
        # Combine the long and short returns
        combined_returns = long_returns + short_returns
        
        # Average along the stocks dimension to get the expected portfolio returns for each date
        portfolio_returns = combined_returns / n_stocks
        
        return portfolio_returns

    def plot_portfolio_returns(self, expected_portfolio_returns):

        '''
        ### View Data
        Time to see how the portfolio did.
        '''
        return self.helper.plot_returns(expected_portfolio_returns.T.sum(), 'Portfolio Returns')

    ## Statistical Tests
    ### Annualized Rate of Return
    def print_annualized_rate_of_return(self, portfolio_ret_mean, portfolio_ret_ste, portfolio_ret_annual_rate):
        return """
        Mean:                       {:.6f}
        Standard Error:             {:.6f}
        Annualized Rate of Return:  {:.2f}%
        """.format(portfolio_ret_mean, portfolio_ret_ste, portfolio_ret_annual_rate)


    ''''
    The annualized rate of return allows you to compare the rate of return from this strategy to other quoted rates of return, which are usually quoted on an annual basis. 

    ### T-Test
    Our null hypothesis ($H_0$) is that the actual mean return from the signal is zero. We'll perform a one-sample, one-sided t-test on the observed mean return, to see if we can reject $H_0$.

    We'll need to first compute the t-statistic, and then find its corresponding p-value. 
    The p-value will indicate the probability of observing a t-statistic equally or more extreme than the one we observed if the null hypothesis were true. 
    A small p-value means that the chance of observing the t-statistic we observed under the null hypothesis is small, and thus casts doubt on the null hypothesis. 
    It's good practice to set a desired level of significance or alpha ($\alpha$) _before_ computing the p-value, and then reject the null hypothesis if $p < \alpha$.

    For this project, we'll use $\alpha = 0.05$, since it's a common value to use.

    Implement the `analyze_alpha` function to perform a t-test on the sample of portfolio returns. We've imported the `scipy.stats` module for you to perform the t-test.

    Note: [`scipy.stats.ttest_1samp`](https://docs.scipy.org/doc/scipy-1.0.0/reference/generated/scipy.stats.ttest_1samp.html) performs a two-sided test, so divide the p-value by 2 to get 1-sided p-value
    '''

    def analyze_alpha(self, expected_portfolio_returns_by_date):
        """
        Perform a t-test with the null hypothesis being that the expected mean return is zero.
        
        Parameters
        ----------
        expected_portfolio_returns_by_date : Pandas Series
            Expected portfolio returns for each date
        
        Returns
        -------
        t_value
            T-statistic from t-test
        p_value
            Corresponding p-value
        """

        # Perform the t-test
        t_value, p_value_two_sided = stats.ttest_1samp(expected_portfolio_returns_by_date.astype(float), 0.0)
        
        # Convert to one-sided p-value
        p_value_one_sided = p_value_two_sided / 2.0
        
        return t_value, p_value_one_sided

    '''
    ### View Data
    Let's see what values we get with our portfolio. After you run this, make sure to answer the question below.
    '''
    def print_alpha_analysis(self, t_value, p_value):
        return """
        Alpha analysis:
        t-value:        {:.3f}
        p-value:        {:.6f}
        """.format(t_value, p_value)

    '''### Question: What p-value did you observe? And what does that indicate about your signal?
    p-value 0.073359 indicates that it is not strong enough to confidently reject the null hypothesis and it's not high enough to strongly support the null hypothesis.

    It indicates that there's about 7.3% chance of observing a t-value as extreme as 1.476 if the true mean return were zero. Therefore, caution should be exercised in drawing strong conclusions based on this data.
    '''


    def run(self, ticker, close):
        rows = []

        table_fig = self.data_table(close)

        rows.append(helper.html_plotter(table_fig))

        plot_ticker = self.plot_ticker(ticker, close)
        rows.append(helper.html_plotter(plot_ticker))


        monthly_close = self.resample_prices(close)
        plot_resampled_prices = self.plot_resampled_prices(monthly_close, close, ticker)
        rows.append(helper.html_plotter(plot_resampled_prices))

        monthly_close_returns = self.compute_log_returns(monthly_close)
        plot_monthly_close_returns = self.plot_log_returns(monthly_close_returns, ticker)
        rows.append(helper.html_plotter(plot_monthly_close_returns))

        prev_returns = self.shift_returns(monthly_close_returns, 1)
        plot_previous_returns = self.plot_previous_returns(prev_returns, monthly_close_returns=monthly_close_returns,ticker=ticker)
        rows.append(helper.html_plotter(plot_previous_returns))

        lookahead_returns = self.shift_returns(monthly_close_returns, -1)
        plot_lookahead_returns = self.plot_lookahead_returns(lookahead_returns, monthly_close_returns=monthly_close_returns,ticker=ticker)
        rows.append(helper.html_plotter(plot_lookahead_returns))


        top_bottom_n = 50
        df_long = self.get_top_n(prev_returns, top_bottom_n)
        top_long = self.print_top_long(df_long)
        rows.append(helper.html_text(top_long))

        df_short = self.get_top_n(-1*prev_returns, top_bottom_n)
        top_short = self.print_top_short(df_short)
        rows.append(helper.html_text(top_short))


        expected_portfolio_returns = self.portfolio_returns(df_long, df_short, lookahead_returns, 2*top_bottom_n)
        print(f'expected_portfolio_returns: {expected_portfolio_returns}')

        plot_portfolio_returns = self.plot_portfolio_returns(expected_portfolio_returns=expected_portfolio_returns)
        rows.append(helper.html_plotter(plot_portfolio_returns, include_plotlyjs=True))

        expected_portfolio_returns_by_date = expected_portfolio_returns.T.sum().dropna()
        print(expected_portfolio_returns_by_date)
        portfolio_ret_mean = expected_portfolio_returns_by_date.mean()
        portfolio_ret_ste = expected_portfolio_returns_by_date.sem()
        portfolio_ret_annual_rate = (np.exp(portfolio_ret_mean * 12) - 1) * 100
        annualized_rate_of_return = self.print_annualized_rate_of_return(portfolio_ret_mean=portfolio_ret_mean,portfolio_ret_ste=portfolio_ret_ste, portfolio_ret_annual_rate=portfolio_ret_annual_rate)
        rows.append(helper.html_text(annualized_rate_of_return))

        t_value, p_value = self.analyze_alpha(expected_portfolio_returns_by_date)
        alpha_analysis = self.print_alpha_analysis(t_value=t_value, p_value=p_value)
        rows.append(helper.html_text(alpha_analysis))

        return rows
