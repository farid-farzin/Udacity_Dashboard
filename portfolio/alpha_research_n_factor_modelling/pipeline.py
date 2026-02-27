import cvxpy as cvx
import numpy as np
import pandas as pd
import time
import project_tests
import matplotlib.pyplot as plt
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


'''
Load Packages
'''
plt.style.use('ggplot')
plt.rcParams['figure.figsize'] = (14, 8)

'''Data Bundle
We'll be using Zipline to handle our data. We've created a end of day data bundle for 
this project. Run the cell below to register this data bundle in zipline.
'''
os.environ['ZIPLINE_ROOT'] = os.path.join(os.path.expanduser('~'), '.zipline')

ingest_func = bundles.csvdir.csvdir_equities(['daily'], os.environ['ZIPLINE_ROOT'])
bundles.register(alfa_helper.EOD_BUNDLE_NAME, ingest_func)


'''
Build Pipeline Engine
We'll be using Zipline's pipeline package to access our data for this project. 
To use it, we must build a pipeline engine. Run the cell below to build the engine.
'''


universe = AverageDollarVolume(window_length=120).top(500) 
trading_calendar = get_calendar('NYSE') 

bundle_data = bundles.load(alfa_helper.EOD_BUNDLE_NAME)
engine = alfa_helper.build_pipeline_engine(bundle_data, trading_calendar)

# universe_end_date = pd.Timestamp('2016-01-05', tz='UTC')

equities = bundle_data.asset_finder.equities_sids
sessions = bundle_data.equity_daily_bar_reader.sessions

if not sessions.empty:
    latest_session = sessions[-1]
    print(f"Latest session in the bundle: {latest_session}")

    # Now set this as your universe_end_date
    universe_end_date = pd.Timestamp(latest_session).tz_localize(None)
else:
    print("No sessions found in the bundle.")

print(f"universe_end_date type: {type(universe_end_date)}")



universe_tickers = engine\
    .run_pipeline(
        Pipeline(screen=universe, domain = US_EQUITIES),
        universe_end_date,
        universe_end_date)\
    .index.get_level_values(1)\
    .values.tolist()
    
# print(universe_tickers)

'''
Get Returns
'''

from zipline.data.data_portal import DataPortal


data_portal = DataPortal(
    bundle_data.asset_finder,
    trading_calendar=trading_calendar,
    first_trading_day=bundle_data.equity_daily_bar_reader.first_trading_day,
    equity_minute_reader=None,
    equity_daily_reader=bundle_data.equity_daily_bar_reader,
    adjustment_reader=bundle_data.adjustment_reader)


def get_pricing(data_portal, trading_calendar, assets, start_date, end_date, field='close'):
    end_dt = pd.Timestamp(end_date.strftime('%Y-%m-%d'))
    start_dt = pd.Timestamp(start_date.strftime('%Y-%m-%d'))

    # Adjust if the start or end date is not a trading session
    if not trading_calendar.is_session(end_dt):
        end_dt = trading_calendar.previous_session_label(end_dt)
    if not trading_calendar.is_session(start_dt):
        start_dt = trading_calendar.next_session_label(start_dt)

    # Get the index locations for start and end dates in the trading calendar
    end_loc = trading_calendar.closes.index.get_loc(end_dt)
    start_loc = trading_calendar.closes.index.get_loc(start_dt)

    # Calculate the number of bars
    bar_count = end_loc - start_loc

    # # Print the values to verify
    # print("Start Date:", start_dt)
    # print("End Date:", end_dt)
    # print("Start Location:", start_loc)
    # print("End Location:", end_loc)
    # print("Bar Count:", bar_count)

    # Fetch the historical data
    return data_portal.get_history_window(
        assets=assets,
        end_dt=end_dt,
        bar_count=1000, #bar_count,
        frequency='1d',
        field=field,
        data_frequency='daily')

# Example usage
five_year_returns = get_pricing(
    data_portal,
    trading_calendar,
    universe_tickers,
    universe_end_date - pd.DateOffset(years=5),
    universe_end_date).pct_change()[1:].fillna(0)

# print(five_year_returns)


'''
Statical Risk Model
'''

'''
Fit PCA
'''

from sklearn.decomposition import PCA


def fit_pca(returns, num_factor_exposures, svd_solver):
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


project_tests.test_fit_pca(fit_pca)


num_factor_exposures = 20
pca = fit_pca(five_year_returns, num_factor_exposures, 'full')

# print(pca.components_)

plt.bar(np.arange(num_factor_exposures), pca.explained_variance_ratio_)

'''
Factor Betas
'''

def factor_betas(pca, factor_beta_indices, factor_beta_columns):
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
    components = pca.components_.T

    # Create a DataFrame for the factor betas
    factor_betas = pd.DataFrame(components, index=factor_beta_indices, columns=factor_beta_columns)

    return factor_betas


project_tests.test_factor_betas(factor_betas)


risk_model = {}
risk_model['factor_betas'] = factor_betas(pca, five_year_returns.columns.values, np.arange(num_factor_exposures))

# print(risk_model['factor_betas'])

'''
Factor Returns
'''

def factor_returns(pca, returns, factor_return_indices, factor_return_columns):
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
    factor_returns_scores = pca.transform(returns)

    # Create a DataFrame for the factor returns
    factor_returns_df = pd.DataFrame(factor_returns_scores, index=factor_return_indices, columns=factor_return_columns)

    return factor_returns_df


project_tests.test_factor_returns(factor_returns)


risk_model['factor_returns'] = factor_returns(
    pca,
    five_year_returns,
    five_year_returns.index,
    np.arange(num_factor_exposures))

risk_model['factor_returns'].cumsum().plot(legend=None)

'''
Factor Covariance Matrix
'''

def factor_cov_matrix(factor_returns, ann_factor):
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

project_tests.test_factor_cov_matrix(factor_cov_matrix)

ann_factor = 252
risk_model['factor_cov_matrix'] = factor_cov_matrix(risk_model['factor_returns'], ann_factor)

# print(risk_model['factor_cov_matrix'])

'''
Idiosyncratic Variance Matrix
'''

def idiosyncratic_var_matrix(returns, factor_returns, factor_betas, ann_factor):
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
    annualized_idiosyncratic_var = idiosyncratic_var * ann_factor

    # Create a diagonal matrix with the annualized idiosyncratic variances
    idiosyncratic_var_matrix = pd.DataFrame(np.diag(annualized_idiosyncratic_var), 
                                            index=returns.columns, 
                                            columns=returns.columns)

    return idiosyncratic_var_matrix


project_tests.test_idiosyncratic_var_matrix(idiosyncratic_var_matrix)

risk_model['idiosyncratic_var_matrix'] = idiosyncratic_var_matrix(five_year_returns, risk_model['factor_returns'], risk_model['factor_betas'], ann_factor)

# print(risk_model['idiosyncratic_var_matrix'])

'''
Idiosyncratic Variance Vector
'''
def idiosyncratic_var_vector(returns, idiosyncratic_var_matrix):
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


project_tests.test_idiosyncratic_var_vector(idiosyncratic_var_vector)

risk_model['idiosyncratic_var_vector'] = idiosyncratic_var_vector(five_year_returns, risk_model['idiosyncratic_var_matrix'])

# print(risk_model['idiosyncratic_var_vector'])

'''
Predict using the Risk Model
'''

def predict_portfolio_risk(factor_betas, factor_cov_matrix, idiosyncratic_var_matrix, weights):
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


project_tests.test_predict_portfolio_risk(predict_portfolio_risk)

all_weights = pd.DataFrame(np.repeat(1/len(universe_tickers), len(universe_tickers)), universe_tickers)

predict_portfolio_risk(
    risk_model['factor_betas'],
    risk_model['factor_cov_matrix'],
    risk_model['idiosyncratic_var_matrix'],
    all_weights)

'''
Create alpha factors
'''

'''
Momentum 1 Year Factor
'''

from zipline.pipeline.factors import Returns

def momentum_1yr(window_length, universe, sector):
    return Returns(window_length=window_length, mask=universe) \
        .demean(groupby=sector) \
        .rank() \
        .zscore()


'''
Mean Reversion 5 Day Sector Neutral Factor
'''
from zipline.pipeline.factors import Returns
          
def mean_reversion_5day_sector_neutral(window_length, universe, sector):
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


project_tests.test_mean_reversion_5day_sector_neutral(mean_reversion_5day_sector_neutral)

factor_start_date = universe_end_date - pd.DateOffset(years=2, days=2)
sector = alfa_helper.Sector()
window_length = 5

pipeline = Pipeline(screen=universe)
pipeline.add(
    mean_reversion_5day_sector_neutral(window_length, universe, sector),
    'Mean_Reversion_5Day_Sector_Neutral')
engine.run_pipeline(pipeline, factor_start_date, universe_end_date)