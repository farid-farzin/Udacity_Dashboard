
import numpy as np
import pandas as pd
from helper.smart_beta_portfolio_optimisation_helper import SbpoHelper
import helper.main as helper 
import cvxpy as cvx


class SmartBata:

    def __init__(self, df, close, volume, dividends):
        self.rows = []
        self.df = df
        self.close = close
        self.volume = volume
        self.dividends = dividends
        self.helper = SbpoHelper()

        # # Ensure data is sorted by date for rolling window calculation
        # self.high = high.sort_index(ascending=True)
        # self.low = low.sort_index(ascending=True)
        # self.ticker = ticker

        # self.lookback_days = 50
        pass


    def generate_dollar_volume_weights(self,):
        """
        Generate dollar volume weights.

        Parameters
        ----------
        close : DataFrame
            Close price for each ticker and date
        volume : str
            Volume for each ticker and date

        Returns
        -------
        dollar_volume_weights : DataFrame
            The dollar volume weights for each ticker and date
        """
        assert self.close.index.equals(self.volume.index)
        assert self.close.columns.equals(self.volume.columns)

        
        # Calculate the dollar volume
        dollar_volume = self.close * self.volume

        # Calculate the total dollar volume for each date
        total_dollar_volume = dollar_volume.sum(axis=1)

        # Calculate the weights
        self.index_weights = dollar_volume.div(total_dollar_volume, axis=0)

    

    def plot_dollar_volume_weights(self,):
        self.generate_dollar_volume_weights()
        title = "Index Weights"

        self.rows.append(helper.html_plotter(
           self.helper.plot_weights(self.index_weights, title)
        ))


    def calculate_dividend_weights(self):
        """
        Calculate dividend weights.

        Parameters
        ----------
        dividends : DataFrame
            Dividend for each stock and date

        Returns
        -------
        dividend_weights : DataFrame
            Weights for each stock and date
        """
        # Calculate cumulative dividends for each stock
        cumulative_dividends = self.dividends.cumsum()

        # Calculate total cumulative dividends for each date
        total_cumulative_dividends = cumulative_dividends.sum(axis=1)

        # Calculate the weights using cumulative dividends
        self.etf_weights = cumulative_dividends.divide(total_cumulative_dividends, axis=0)

        # Replace instances where total is 0 with NaN
        self.etf_weights[total_cumulative_dividends == 0] = np.nan

    
    def plot_dividend_weights(self):
        self.calculate_dividend_weights()
        self.rows.append(helper.html_plotter(
           self.helper.plot_weights(self.etf_weights, 'ETF Weights')
        ))



    def generate_returns(self, prices):
        """
        Generate returns for ticker and date.

        Parameters
        ----------
        prices : DataFrame
            Price for each ticker and date

        Returns
        -------
        returns : Dataframe
            The returns for each ticker and date
        """
        # Calculate the percentage change in prices, which represents the returns
        self.returns = prices.pct_change()

    
    def plot_returns(self):
        self.generate_returns(self.close)
        self.rows.append(helper.html_plotter(
            self.helper.plot_returns(self.returns, 'Close Returns')   
        ))    


    def generate_weighted_returns(self, returns, weights):
        """
        Generate weighted returns.

        Parameters
        ----------
        returns : DataFrame
            Returns for each ticker and date
        weights : DataFrame
            Weights for each ticker and date

        Returns
        -------
        weighted_returns : DataFrame
            Weighted returns for each ticker and date
        """
        # Ensure the indices and columns of 'returns' and 'weights' match
        assert returns.index.equals(weights.index)
        assert returns.columns.equals(weights.columns)

        # Calculate weighted returns for each ticker
        weighted_returns = returns * weights

        return weighted_returns
    

    def plot_weighted_returns(self):
        self.index_weighted_returns = self.generate_weighted_returns(self.returns, self.index_weights)
        self.etf_weighted_returns = self.generate_weighted_returns(self.returns, self.etf_weights)
        self.rows.append(helper.html_plotter(
            self.helper.plot_returns(self.index_weighted_returns, 'Index Returns')
        ))  
        self.rows.append(helper.html_plotter(
            self.helper.plot_returns(self.etf_weighted_returns, 'ETF Returns')
        )) 



    def calculate_cumulative_returns(self, returns):
        """
        Calculate cumulative returns.

        Parameters
        ----------
        returns : DataFrame
            Returns for each ticker and date

        Returns
        -------
        cumulative_returns : Pandas Series
            Cumulative returns for each date
        """
        return (returns.sum(axis=1)+1).cumprod() 
    
    def plot_cumulative_returns(self):
        self.index_weighted_cumulative_returns = self.calculate_cumulative_returns(self.index_weighted_returns)
        self.etf_weighted_cumulative_returns = self.calculate_cumulative_returns(self.etf_weighted_returns)

        self.rows.append(helper.html_plotter(
            self.helper.plot_benchmark_returns(self.index_weighted_cumulative_returns, self.etf_weighted_cumulative_returns, 'Smart Beta ETF vs Index')
        )) 

    def tracking_error(self, benchmark_returns_by_date, etf_returns_by_date):
        """
        Calculate the tracking error.

        Parameters
        ----------
        benchmark_returns_by_date : Pandas Series
            The benchmark returns for each date
        etf_returns_by_date : Pandas Series
            The ETF returns for each date

        Returns
        -------
        tracking_error : float
            The tracking error
        """
        assert benchmark_returns_by_date.index.equals(etf_returns_by_date.index)
        
        # Calculate the difference in returns
        return_difference = etf_returns_by_date - benchmark_returns_by_date

        # Calculate the sample standard deviation of the return difference
        sample_std_dev = np.std(return_difference, ddof=1)

        # Calculate the annualized tracking error
        annualized_tracking_error = np.sqrt(252) * sample_std_dev

        return annualized_tracking_error
    

    def print_tracking_error(self):
        smart_beta_tracking_error = self.tracking_error(np.sum(self.index_weighted_returns, 1), np.sum(self.etf_weighted_returns, 1))
        output = 'Smart Beta Tracking Error: {}'.format(smart_beta_tracking_error)
        self.rows.append(helper.html_text(
            output
        )) 


    def get_covariance_returns(self,returns):
        """
        Calculate covariance matrices.

        Parameters
        ----------
        returns : DataFrame
            Returns for each ticker and date

        Returns
        -------
        returns_covariance  : 2 dimensional Ndarray
            The covariance of the returns
        """
        # Replace NaN values with zeros
        returns_cleaned = returns.fillna(0)

        # Transpose the DataFrame to have stocks as rows and then calculate the covariance matrix
        returns_covariance = np.cov(returns_cleaned.T)

        return returns_covariance
    

    def plot_covariance_retuns(self):
        self.covariance_returns = self.get_covariance_returns(self.returns)
        self.covariance_returns = pd.DataFrame(self.covariance_returns, self.returns.columns, self.returns.columns)

        covariance_returns_correlation = np.linalg.inv(np.diag(np.sqrt(np.diag(self.covariance_returns))))
        covariance_returns_correlation = pd.DataFrame(
            covariance_returns_correlation.dot(self.covariance_returns).dot(covariance_returns_correlation),
            self.covariance_returns.index,
            self.covariance_returns.columns)


        self.rows.append(helper.html_plotter(
            self.helper.plot_covariance_returns_correlation(
            covariance_returns_correlation,
            'Covariance Returns Correlation Matrix')
        )) 


    def get_optimal_weights(self, covariance_returns, index_weights, scale=2.0):
        """
        Find the optimal weights.

        Parameters
        ----------
        covariance_returns : 2 dimensional Ndarray
            The covariance of the returns
        index_weights : Pandas Series
            Index weights for all tickers at a period in time
        scale : int
            The penalty factor for weights the deviate from the index 
        Returns
        -------
        x : 1 dimensional Ndarray
            The solution for x
        """
        assert len(covariance_returns.shape) == 2
        assert len(index_weights.shape) == 1
        assert covariance_returns.shape[0] == covariance_returns.shape[1] == index_weights.shape[0]

        # Number of stocks
        n = covariance_returns.shape[0]

        # Portfolio weights as optimization variable
        x = cvx.Variable(n)

        # Portfolio variance
        portfolio_variance = cvx.quad_form(x, covariance_returns)

        # Distance from index weights
        distance_from_index = cvx.norm(x - index_weights, 2)

        # Objective function
        objective = cvx.Minimize(portfolio_variance + scale * distance_from_index)

        # Constraints: weights sum to 1 and all weights are non-negative
        constraints = [cvx.sum(x) == 1, x >= 0]

        # Optimization problem
        problem = cvx.Problem(objective, constraints)
        problem.solve(solver=cvx.SCS)

        return x.value

    def get_optimal_single_rebalance_etf_weights(self):
        raw_optimal_single_rebalance_etf_weights = self.get_optimal_weights(self.covariance_returns.values, self.index_weights.iloc[-1])
        return pd.DataFrame(
            np.tile(raw_optimal_single_rebalance_etf_weights, (len(self.returns.index), 1)),
            self.returns.index,
            self.returns.columns)
    

    def plot_benchmark_returns(self):
        self.optim_etf_returns = self.generate_weighted_returns(self.returns, self.get_optimal_single_rebalance_etf_weights())
        self.optim_etf_cumulative_returns = self.calculate_cumulative_returns(self.optim_etf_returns)

        self.rows.append(helper.html_plotter(
            self.helper.plot_benchmark_returns(self.index_weighted_cumulative_returns, self.optim_etf_cumulative_returns, 'Optimized ETF vs Index')
        )) 

    def print_optim_etf_tracking_error(self):
        optim_etf_tracking_error = self.tracking_error(np.sum(self.index_weighted_returns, 1), np.sum(self.optim_etf_returns, 1))
        self.rows.append(helper.html_text(
            'Optimized ETF Tracking Error: {}'.format(optim_etf_tracking_error)
        )) 


    def rebalance_portfolio(self, returns, index_weights, shift_size, chunk_size):
        """
        Get weights for each rebalancing of the portfolio.

        Parameters
        ----------
        returns : DataFrame
            Returns for each ticker and date
        index_weights : DataFrame
            Index weight for each ticker and date
        shift_size : int
            The number of days between each rebalance
        chunk_size : int
            The number of days to look in the past for rebalancing

        Returns
        -------
        all_rebalance_weights  : list of Ndarrays
            The ETF weights for each point they are rebalanced
        """
        assert returns.index.equals(index_weights.index)
        assert returns.columns.equals(index_weights.columns)
        assert shift_size > 0
        assert chunk_size >= 0
        
        all_rebalance_weights = []

        # Iterate over the returns DataFrame in steps of shift_size
        for start in range(0, len(returns) - chunk_size, shift_size):
            # Define the end of the chunk
            end = start + chunk_size

            # Slice the returns and index_weights for this period
            period_returns = returns.iloc[start:end]
            period_index_weights = index_weights.iloc[end-1]

            # Calculate covariance of the returns
            covariance_returns = self.get_covariance_returns(period_returns)

            # Calculate optimal weights
            optimal_weights = self.get_optimal_weights(covariance_returns, period_index_weights)

            # Append the optimal weights to the list
            all_rebalance_weights.append(optimal_weights)

        return all_rebalance_weights
    
    def get_all_rebalance_weights(self):
        chunk_size = 250
        self.shift_size = 5
        self.all_rebalance_weights = self.rebalance_portfolio(self.returns, self.index_weights, self.shift_size, chunk_size)

    def get_portfolio_turnover(self, all_rebalance_weights, shift_size, rebalance_count, n_trading_days_in_year=252):
        """
        Calculage portfolio turnover.

        Parameters
        ----------
        all_rebalance_weights : list of Ndarrays
            The ETF weights for each point they are rebalanced
        shift_size : int
            The number of days between each rebalance
        rebalance_count : int
            Number of times the portfolio was rebalanced
        n_trading_days_in_year: int
            Number of trading days in a year

        Returns
        -------
        portfolio_turnover  : float
            The portfolio turnover
        """


        assert shift_size > 0
        assert rebalance_count > 0
        
        assert shift_size > 0
        assert rebalance_count > 0


        # Handle None values in all_rebalance_weights
        all_rebalance_weights = [np.zeros_like(all_rebalance_weights[0]) if w is None else w for w in all_rebalance_weights]

        # Initialize total turnover
        total_turnover = 0

        # Calculate the sum of absolute differences in weights between each rebalancing
        for i in range(1, len(all_rebalance_weights)):
            weight_diff = all_rebalance_weights[i] - all_rebalance_weights[i - 1]
            total_turnover += np.abs(weight_diff).sum()


        # Calculate the number of rebalance events per year
        rebalance_events_per_year = n_trading_days_in_year / shift_size

        # Annualize the turnover
        annualized_turnover = total_turnover / rebalance_count * rebalance_events_per_year

        return annualized_turnover
    

    def print_portfolio_turnover(self):
        self.get_all_rebalance_weights()

        self.rows.append(helper.html_text(
            'Portfolio turnover: {}'.format(self.get_portfolio_turnover(self.all_rebalance_weights, self.shift_size, len(self.all_rebalance_weights) - 1)) 
        )) 


    
    def run(self,):   
        self.plot_dollar_volume_weights()
        self.plot_dividend_weights()
        self.plot_returns()
        self.plot_weighted_returns()
        self.plot_cumulative_returns()
        self.print_tracking_error()
        self.plot_covariance_retuns()
        self.plot_benchmark_returns()
        self.print_optim_etf_tracking_error()
        self.print_portfolio_turnover()
        return self.rows
