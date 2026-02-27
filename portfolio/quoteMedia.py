import pandas as pd
from zipline.data.bundles import register
from zipline.utils.calendar_utils import get_calendar
import requests

QUOTEMEDIA_API_KEY = '501'  # Replace with your actual API key
USERNAME = 'farid.farzin'  # Replace with your actual username
PASSWORD = 'TVDNtvcdk3659'  # Replace with your actual password

def get_sid(wmid, username, password):
    url = "https://app.quotemedia.com/auth/p/authenticate/v0/"
    headers = {
        'Content-Type': 'application/json'
    }
    payload = {
        "wmId": wmid,
        "username": username,
        "password": password
    }
    
    response = requests.post(url, headers=headers, json=payload)
    response.raise_for_status()
    data = response.json()

    if data.get('code', {}).get('value') != 0:
        raise ValueError(f"Authentication failed: {data.get('code', {}).get('name')}")
    
    return data['sid']

def fetch_snap_quotes(api_key, symbols, sid):
    url = "https://app.quotemedia.com/data/getSnapQuotes.xml"
    params = {
        'webmasterId': api_key,
        'symbols': ','.join(symbols),
        'expire': 'all',
        'sid': sid,
    }

    try:
        response = requests.get(url, params=params)
        response.raise_for_status()

        # Ensure response is in XML format and parse it
        if 'xml' in response.headers.get('Content-Type'):
            data = pd.read_xml(response.content, xpath='.//pricedata')
        else:
            raise ValueError("Unexpected response format: not XML")

        # Print the data to understand its structure
        print("Snap Quotes Data:\n", data.head())

        return data

    except requests.exceptions.HTTPError as http_err:
        print(f"HTTP error occurred: {http_err}")  # Print the HTTP error
    except ValueError as val_err:
        print(f"Value error occurred: {val_err}")  # Print value errors
    except Exception as err:
        print(f"An error occurred: {err}")  # Print any other error
    return pd.DataFrame()  # Return an empty DataFrame in case of an error

def fetch_full_history(api_key, symbol, start_date, end_date, sid):
    url = "https://app.quotemedia.com/data/getFullHistory.xml"
    params = {
        'webmasterId': api_key,
        'symbol': symbol,
        'start': start_date,
        'end': end_date,
        'sid': sid,
    }

    try:
        response = requests.get(url, params=params)
        response.raise_for_status()

        # Ensure response is in XML format and parse it
        if 'xml' in response.headers.get('Content-Type'):
            data = pd.read_xml(response.content, xpath='.//eoddata')
        else:
            raise ValueError("Unexpected response format: not XML")

        # Print the data to understand its structure
        print("Full History Data:\n", data.head())

        return data

    except requests.exceptions.HTTPError as http_err:
        print(f"HTTP error occurred: {http_err}")  # Print the HTTP error
    except ValueError as val_err:
        print(f"Value error occurred: {val_err}")  # Print value errors
    except Exception as err:
        print(f"An error occurred: {err}")  # Print any other error
    return pd.DataFrame()  # Return an empty DataFrame in case of an error

def ingest_function(environ, asset_db_writer, minute_bar_writer,
                    daily_bar_writer, adjustment_writer, calendar, start_session,
                    end_session, cache, show_progress, output_dir):
    
    api_key = QUOTEMEDIA_API_KEY
    username = USERNAME
    password = PASSWORD
    wmid = QUOTEMEDIA_API_KEY
    symbols = ['AAPL', 'MSFT', 'GOOG']  # Example symbols

    try:
        sid = get_sid(wmid, username, password)
        
        # Fetch snap quotes
        snap_data = fetch_snap_quotes(api_key, symbols, sid)
        if snap_data.empty:
            print("No snap quotes data fetched, skipping writing to daily bar writer.")
            return
        
        # Fetch full history for a specific symbol within a date range
        history_data = fetch_full_history(api_key, 'MSFT', '2023-06-01', '2023-06-30', sid)
        if history_data.empty:
            print("No historical data fetched, skipping writing to daily bar writer.")
            return

        # Ensure the 'datetime' column exists for snap quotes
        if 'datetime' not in snap_data.columns:
            raise KeyError("Snap quotes data does not contain 'datetime' column.")
        if 'datetime' not in history_data.columns:
            raise KeyError("Historical data does not contain 'datetime' column.")

        # Process snap quotes data
        snap_data['date'] = pd.to_datetime(snap_data['datetime']).dt.date
        snap_data.set_index(['date', 'symbol'], inplace=True)

        # Process full history data
        history_data['date'] = pd.to_datetime(history_data['datetime']).dt.date
        history_data.set_index(['date', 'symbol'], inplace=True)

        daily_bar_writer.write(snap_data)
        daily_bar_writer.write(history_data)
    except ValueError as e:
        print(f"Error during ingest function: {e}")
    except KeyError as e:
        print(f"Key error during data processing: {e}")

calendar = get_calendar('NYSE')

register(
    'quotemedia_bundle',
    ingest_function,
    calendar_name='NYSE',
    start_session=calendar.first_session,
    end_session=calendar.last_session,
)

if __name__ == '__main__':
    from zipline.data.bundles.core import ingest
    ingest('quotemedia_bundle')