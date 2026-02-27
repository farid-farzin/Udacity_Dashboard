import pandas as pd
import os
import tempfile
import zipfile
import glob
from tqdm import tqdm
import math
import requests
import plotly.graph_objs as go


color_scheme = {
    'index': '#B6B2CF',
    'etf': '#2D3ECF',
    'tracking_error': '#6F91DE',
    'df_header': 'silver',
    'df_value': 'white',
    'df_line': 'silver',
    'heatmap_colorscale': [(0, '#6F91DE'), (0.5, 'grey'), (1, 'red')],
    'background_label': '#9dbdd5',
    'low_value': '#B6B2CF',
    'high_value': '#2D3ECF',
    'y_axis_2_text_color': 'grey',
    'shadow': 'rgba(0, 0, 0, 0.75)',
    'major_line': '#2D3ECF',
    'minor_line': '#B6B2CF',
    'main_line': 'black'}


def download_quandl_dataset(quandl_api_key, database, dataset, save_path, columns, tickers, start_date, end_date):
    """
    Download a dataset from Quandl and save it to `save_path`.
    Filter by columns, tickers, and date
    :param quandl_api_key: The Quandl API key
    :param database: The Quandl database to download from
    :param dataset: The dataset to download
    :param save_path: The path to save the dataset
    :param columns: The columns to save
    :param tickers: The tickers to save
    :param start_date: The rows to save that are older than this date
    :param end_date: The rows to save that are younger than this date
    """
    scrape_url = 'https://www.quandl.com/api/v3/datatables/{}/{}?qopts.export=true&api_key={}'\
        .format(database, dataset, quandl_api_key)
    scrape_request = requests.get(scrape_url)
    bulk_download_url = scrape_request.json()['datatable_bulk_download']['file']['link']

    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_wiki_file = tmp_dir + 'tmp.zip'

        bulk_download_request = requests.get(bulk_download_url, stream=True, cookies=scrape_request.cookies)
        total_size = int(bulk_download_request.headers.get('content-length', 0));
        block_size = 1024 * 1024
        with open(tmp_wiki_file, 'wb') as f:
            for data in tqdm(
                    bulk_download_request.iter_content(block_size),
                    total=math.ceil(total_size // block_size),
                    unit='MB',
                    unit_scale=True,
                    desc='Downloading Data'):
                f.write(data)

        with tqdm(total=5, desc='Transforming Data', unit='Action') as pbar:
            # Unzip downloaded data
            zip_ref = zipfile.ZipFile(tmp_wiki_file, 'r')
            zip_ref.extractall(tmp_dir)
            zip_ref.close()
            pbar.update(1)

            # Check if the zip file only contains one csv file
            #   We're assuming that Quandl will always give us the data in a single csv file.
            #   If it's different, we want to throw an error.
            csv_files = glob.glob(os.path.join(tmp_dir, '*.csv'))
            assert len(csv_files) == 1,\
                'Bulk download of Quandl Wiki data failed. Wrong number of csv files found. Found {} file(s).'\
                    .format(len(csv_files))
            tmp_csv_file = csv_files[0]

            tmp_df = pd.read_csv(tmp_csv_file)
            pbar.update(1)
            tmp_df['date'] = pd.to_datetime(tmp_df['date'])
            pbar.update(1)

            # Remove unused data and save
            tmp_df = tmp_df[tmp_df['date'].isin(pd.date_range(start_date, end_date))]  # Filter unused dates
            tmp_df = tmp_df[tmp_df['ticker'].isin(tickers)]  # Filter unused tickers
            pbar.update(1)
            tmp_df.to_csv(save_path, columns=columns, index=False)  # Filter unused columns and save
            pbar.update(1)


def generate_config():
    return {'showLink': False, 'displayModeBar': False, 'showAxisRangeEntryBoxes': True}



def html_plotter(fig, include_plotlyjs=True, config={"scrollZoom": True}):

    # Pass the parsed data and layout to FigureWidget
    plot_html = go.FigureWidget(fig).to_html(
        full_html=False, 
        include_plotlyjs=include_plotlyjs, 
        config={**config, "scrollZoom": True, "responsive": True}
    ).replace('<div class="plotly"', '<div class="plotly" style="overflow: hidden;"') \
     .replace('<select', '<select style="pointer-events: auto;"')

    # Create div for plot
    plot_div = f'<div class="plot">{plot_html}</div>'
    
    row = {"plot_div": plot_div}

    return row

def html_text(text):

    # Create div for plot
    text_div = f'<div class="card"><strong>{text}</strong></div>'
    
    row = {"text_div": text_div}

    return row


def log_results(log_name, log_description, results):
    log_file_format = ".txt"
    
    # Convert results to DataFrame (assuming results can be converted)
    results_df = pd.DataFrame(results)
    
    # Ensure all datetime columns are timezone unaware (just in case)
    for col in results_df.columns:
        if pd.api.types.is_datetime64_any_dtype(results_df[col]):
            # Remove timezone if present
            if results_df[col].dt.tz is not None:
                results_df[col] = results_df[col].dt.tz_localize(None)

    # Save results to a text file
    text_file_name = log_name + log_file_format
    text_file_path = os.path.join(os.getcwd(), text_file_name)
    
    # Write DataFrame to a text file
    with open(text_file_path, 'w') as f:
        f.write(results_df.to_string(index=True))  # Save the DataFrame as plain text
    
    # Create a link to the text file
    file_link = f'<a href="{text_file_path}" download>Download {log_description} log file</a>'
    
    row = {"text_div": file_link}

    return row


def html_image(image_base64):

    html_chart = f'''
    <div class="plot-image-container">
        <img src="data:image/png;base64,{image_base64}" alt="Factor Returns" />
    </div>
    '''
    
    row = {"text_div": html_chart}

    return row


def html_header(text, header_level=1):
    """
    Creates an HTML header tag with the given text.

    :param text: Text to be placed in the header.
    :param header_level: The header level (e.g., 1 for <h1>, 2 for <h2>). Default is 1.
    :return: Dictionary with the header HTML string.
    """
    # Ensure header_level is within the valid range of 1 to 6
    header_level = max(1, min(header_level, 6))
    
    # Create the header tag
    header_tag = f'<h{header_level}>{text}</h{header_level}>'
    
    # Wrap the header tag in a div
    header_div = f'<div class="header">{header_tag}</div>'

    return {"text_div": header_div}

def html_table_text(data):
    # Convert the DataFrame to an HTML table string
    html_table_string = data.to_html(
        border=0,
        classes='table',
        max_rows=10,
        max_cols=10,
        index=True
    )

    # Wrap the table in a div with a style for a scrollable window
    scrollable_div = f'''
    <div style="overflow-x:auto; max-height:400px; max-width:100%; overflow-y:auto;">
        {html_table_string}
    </div>
    '''

    return {'text_div': html_table_string}


def html_table(data, max_rows=10, max_cols=10):
    # Start the table
    table_html = '<table>'

    # If data is a DataFrame, handle it accordingly
    if isinstance(data, pd.DataFrame):
        # Reset index to include it in the table
        data = data.reset_index()

        # Truncate columns if necessary (adding 1 to account for the index)
        if len(data.columns) > max_cols + 1:
            cols_to_keep = max_cols // 2
            truncated_columns = data.columns[:cols_to_keep + 1].tolist() + ['...'] + data.columns[-cols_to_keep:].tolist()
            data = data[truncated_columns]

        # Truncate rows if necessary
        if len(data) > max_rows:
            rows_to_keep = max_rows // 2
            data = pd.concat([data.head(rows_to_keep), pd.DataFrame([['...'] * len(data.columns)], columns=data.columns), data.tail(rows_to_keep)])

        # Create header row
        header_row = '<tr>' + ''.join([f'<th>{col}</th>' for col in data.columns]) + '</tr>'
        table_html += header_row

        # Convert DataFrame to list of lists for row processing
        data = data.values.tolist()

    # Process list of lists
    elif isinstance(data, list):
        # Assume the first row is the header if it's not a DataFrame
        header_row = '<tr>' + ''.join([f'<th>{cell}</th>' for cell in data[0]]) + '</tr>'
        table_html += header_row

        # Truncate columns if necessary
        if len(data[0]) > max_cols + 1:
            cols_to_keep = max_cols // 2
            data = [row[:cols_to_keep + 1] + ['...'] + row[-cols_to_keep:] for row in data]

        # Truncate rows if necessary
        if len(data) > max_rows:
            rows_to_keep = max_rows // 2
            data = data[1:rows_to_keep + 1] + [['...'] * len(data[0])] + data[-rows_to_keep:]

    # Create table rows
    for row in data:
        row_html = '<tr>' + ''.join([f'<td>{cell}</td>' for cell in row]) + '</tr>'
        table_html += row_html

    # Close the table
    table_html += '</table>'

    # Wrap the table in a div with a style for a scrollable window
    scrollable_div = f'''
    <div style="overflow-x:auto; max-height:400px; max-width:100%; overflow-y:auto;">
        {table_html}
    </div>
    '''

    # Wrap in a div and return
    return {'text_div': f'<div class="table">{scrollable_div}</div>'}


# def html_table(data):
#     # Start the table
#     table_html = '<table>'

#     # If data is a DataFrame, handle it accordingly
#     if isinstance(data, pd.DataFrame):
#         # Reset index to include it in the table
#         data = data.reset_index()

#         # Create header row
#         header_row = '<tr>' + ''.join([f'<th>{col}</th>' for col in data.columns]) + '</tr>'
#         table_html += header_row

#         # Convert DataFrame to list of lists for row processing
#         data = data.values.tolist()

#     # Process list of lists
#     elif isinstance(data, list):
#         # Assume the first row is the header if it's not a DataFrame
#         header_row = '<tr>' + ''.join([f'<th>{cell}</th>' for cell in data[0]]) + '</tr>'
#         table_html += header_row

#     # Create table rows
#     for row in data:
#         row_html = '<tr>' + ''.join([f'<td>{cell}</td>' for cell in row]) + '</tr>'
#         table_html += row_html

#     # Close the table
#     table_html += '</table>'

#     # Wrap the table in a div with a style for a scrollable window
#     scrollable_div = f'''
#     <div style="overflow-x:auto; max-height:400px; max-width:100%; overflow-y:auto;">
#         {table_html}
#     </div>
#     '''

#     # Wrap in a div and return
#     return {'text_div': f'<div class="table">{scrollable_div}</div>'}


