
import helper.main as helper 
import helper.nlpOnFinancialStatments_helper as nlpOnFinancialStatments_helper

import nltk
import numpy as np
import pandas as pd
import pickle
import pprint
import csv
import ast
from yahoo_fin import news
import requests
import re
import time

from tqdm import tqdm
from bs4 import BeautifulSoup
from collections import defaultdict

from nltk.stem import WordNetLemmatizer
from nltk.corpus import wordnet
from nltk.corpus import stopwords
from sec_api import QueryApi, ExtractorApi

from ixbrlparse import IXBRL
from collections import defaultdict
from io import BytesIO
import os

from selenium import webdriver
from selenium.webdriver.chrome.options import Options
from bs4 import BeautifulSoup
import time

nltk.download('stopwords')
nltk.download('wordnet')

class NlpOnFinancialStatments:

    
    def __init__(self):
        self.rows = []
        self.base_url = "https://www.sec.gov"
        self.headers = {'User-Agent': 'Quant/1.0 (farid.farzin@gmail.com)'}

        extractorApi = ExtractorApi("YOUR_API_KEY")

        self.key_sections = ['Item 1A', 'Item 7', 'Item 7A', 'Item 8']  # Specify the sections you want to extract
        self.tickers = ['AMZN', 'BMY', 'CNP', 'CVX', 'FL', 'FRT', 'HON']

        self.raw_filings_by_ticker = defaultdict(dict)
        self.output_dir = '10k_filings'  # Directory to save the text files
        os.makedirs(self.output_dir, exist_ok=True)


    def get_cik(self, ticker):
        url = "https://www.sec.gov/files/company_tickers.json"
        response = requests.get(url, headers=self.headers)
        response.raise_for_status()
        data = response.json()
        for entry in data.values():
            if entry['ticker'].upper() == ticker.upper():
                return str(entry['cik_str']).zfill(10)
        return None

    def fetch_latest_10k_info(self, cik):
        search_url = f"{self.base_url}/cgi-bin/browse-edgar?action=getcompany&CIK={cik}&type=10-K&count=1&output=atom"
        response = requests.get(search_url, headers=self.headers)
        response.raise_for_status()
        soup = BeautifulSoup(response.content, 'xml')
        entry = soup.find('entry')
        if entry:
            accession_number = entry.find('accession-number').text
            filing_date = entry.find('filing-date').text
            return accession_number, filing_date
        return None, None

    def construct_index_url(self, cik, accession_number):
        acc_no_dash = accession_number.replace('-', '')
        return f"{self.base_url}/Archives/edgar/data/{cik}/{acc_no_dash}/{accession_number}-index.htm"

    def fetch_filing_index(self, index_url):
        response = requests.get(index_url, headers=self.headers)
        response.raise_for_status()
        return response.content

    def parse_index_for_10k(self, index_content):
        soup = BeautifulSoup(index_content, 'html.parser')
        table = soup.find('table', {'class': 'tableFile'})
        if not table:
            return None
        for row in table.find_all('tr'):
            cells = row.find_all('td')
            if len(cells) > 3 and '10-K' in cells[3].get_text(strip=True):
                doc_link = cells[2].find('a', href=True)
                if doc_link:
                    return f"{self.base_url}{doc_link['href']}"
        return None

    # def fetch_document(self, doc_url):
    #     response = requests.get(doc_url, headers=self.headers)
    #     response.raise_for_status()
    #     return response.content

    def fetch_document(self, doc_url):
        # Set up headless browser options
        options = Options()
        options.headless = True
        options.add_argument('--disable-gpu')
        options.add_argument('--no-sandbox')
        options.add_argument('--disable-dev-shm-usage')

        # Initialize the WebDriver
        driver = webdriver.Chrome(options=options)
        driver.get(doc_url)

        # Allow time for JavaScript to execute
        time.sleep(3)  # Adjust sleep time as necessary

        # Retrieve the rendered page source
        page_source = driver.page_source
        driver.quit()

        return page_source

    # def extract_section(self, document_content, section_name):
    #     soup = BeautifulSoup(document_content, 'html.parser')
    #     text = soup.get_text()
    #     start = text.lower().find(section_name.lower())
    #     if start == -1:
    #         return None
    #     end = text.find('Item', start + len(section_name))
    #     return text[start:end].strip()

    def extract_section(self, document_content, section_name):
        soup = BeautifulSoup(document_content, 'html.parser')
        text = soup.get_text(separator='\n')  # Preserve line breaks for better parsing

        # Define patterns to locate the section
        section_start = f'{section_name}.'
        next_section_prefix = 'Item '

        # Locate the start of the section
        start_idx = text.lower().find(section_start.lower())
        if start_idx == -1:
            return None

        # Locate the start of the next section
        end_idx = text.lower().find(next_section_prefix.lower(), start_idx + len(section_start))
        if end_idx == -1:
            end_idx = len(text)  # If no subsequent section, extract till end of document

        # Extract and return the section content
        section_content = text[start_idx:end_idx].strip()
        return section_content

    def save_to_file(self, ticker, filing_date, section_name, content):
        section_name_clean = section_name.replace(' ', '_').replace('/', '_')
        filename = f"{ticker}_{filing_date}_{section_name_clean}.txt"
        filepath = os.path.join(self.output_dir, filename)
        with open(filepath, 'w', encoding='utf-8') as file:
            file.write(content)
        print(f"Saved {section_name} for {ticker} on {filing_date} to {filename}")

    def process_filing(self, index_url, ticker, filing_date):
        try:
            # Fetch the filing index page content
            index_content = self.fetch_filing_index(index_url)
            soup = BeautifulSoup(index_content, 'html.parser')

            # Find all document links in the index page
            doc_table = soup.find('table', {'class': 'tableFile'})
            if not doc_table:
                print(f"No document table found for {ticker} at {index_url}")
                return

            # Iterate over each row in the document table to find relevant documents
            for row in doc_table.find_all('tr'):
                cells = row.find_all('td')
                if len(cells) > 3:
                    doc_type = cells[3].get_text(strip=True)
                    doc_link_tag = cells[2].find('a', href=True)
                    if doc_link_tag and '10-K' in doc_type:
                        doc_url = f"{self.base_url}{doc_link_tag['href']}"
                        print(f"Found 10-K document for {ticker}: {doc_url}")

                        # Fetch the main 10-K document content
                        document_content = self.fetch_document(doc_url)

                        # Extract and save each key section
                        for section in self.key_sections:
                            content = self.extract_section(document_content, section)
                            if content:
                                self.save_to_file(ticker, filing_date, section, content)
                            else:
                                print(f"Section {section} not found in 10-K for {ticker}")

                        # Exit after processing the main 10-K document
                        return

            print(f"No 10-K document found for {ticker} at {index_url}")

        except Exception as e:
            print(f"An error occurred while processing {ticker} at {index_url}: {e}")

    def get_data(self):
        for ticker in self.tickers:
            print(f"Processing {ticker}...")
            cik = self.get_cik(ticker)
            if not cik:
                print(f"CIK not found for {ticker}")
                continue
            accession_number, filing_date = self.fetch_latest_10k_info(cik)
            if not accession_number:
                print(f"No recent 10-K filing found for {ticker}")
                continue
            index_url = self.construct_index_url(cik, accession_number)
            self.process_filing(index_url, ticker, filing_date)
            time.sleep(0.5)  # Respect SEC's rate limits


    # def get_10k_data(self):
    #     """
    #     Fetches and stores 10-K filing data for the given tickers in raw_fillings_by_ticker.
    #     Returns a defaultdict(dict) where each ticker maps to {file_date: 10-k content}.

    #     :return: defaultdict(dict) containing ticker and filing content by date.
    #     """

    #     filing_results = self.fetch_10k_filings()

    #     # Process each filing result
    #     for url, form_type, filing_date in filing_results:
    #         try:
    #             cik_from_url = url.split("/")[6].lstrip('0')

    #             print(url)
    #             for ticker in self.tickers:
    #                 cik_value = self.get_cik(ticker).lstrip('0')
    #                 print(f"Ticker: {ticker}, CIK from get_cik: {cik_value}, Extracted CIK: {cik_from_url}")
    #                 if cik_value == cik_from_url:
    #                     matching_ticker = ticker
    #                     break
    #             else:
    #                 matching_ticker = None

    #             if not ticker:
    #                 print(f"Ticker not found for CIK {cik_from_url}")
    #                 continue

    #             # Download filing content
    #             response = requests.get(url, headers=self.headers)
    #             response.raise_for_status()

    #             # Extract the content as text
    #             filing_content = response.text

    #             # Store in raw_fillings_by_ticker
    #             self.raw_fillings_by_ticker[ticker][filing_date] = filing_content
    #             print(f"Fetched 10-K filing for {ticker}: {filing_date}")

    #         except Exception as e:
    #             print(f"Error fetching 10-K data from {url}: {e}")



    # def get_documents(self):
    #     """
    #     Extract the documents from the text

    #     Parameters
    #     ----------
    #     text : str
    #         The text with the document strings inside

    #     Returns
    #     -------
    #     extracted_docs : list of str
    #         The document strings found in `text`
    #     """
    #     self.get_10k_data()

    #     self.filling_documents_by_ticker = {}

    #     for ticker, raw_fillings in self.raw_fillings_by_ticker.items():
    #         self.filling_documents_by_ticker[ticker] = {}
    #         for file_date, filling in tqdm(raw_fillings.items(), desc='Getting Documents from {} Fillings'.format(ticker), unit='filling'):
    #             # Define the pattern to capture text between <DOCUMENT> and </DOCUMENT> tags
    #             doc_pattern = re.compile(r'<DOCUMENT>(.*?)</DOCUMENT>', re.DOTALL)

    #             # Use re.findall to extract all matching patterns
    #             extracted_docs = doc_pattern.findall(filling)


    #             if not extracted_docs:
    #                 print(f"No <DOCUMENT> tags found for ticker {ticker} on {file_date}. Skipping.")
    #                 continue
                        
    #             self.filling_documents_by_ticker[ticker][file_date] = extracted_docs


    #         print('\n\n'.join([
    #             'Document {} Filed on {}:\n{}...'.format(doc_i, file_date, doc[:200])
    #             for file_date, docs in self.filling_documents_by_ticker[ticker].items()
    #             for doc_i, doc in enumerate(docs)][:3]))
            


    def get_document_type(self, doc):
        """
        Return the document type lowercased

        Parameters
        ----------
        doc : str
            The document string

        Returns
        -------
        doc_type : str
            The document type lowercased
        """
        
        type_pattern = re.compile(r'<TYPE>[^\n]+')
        match = type_pattern.search(doc)
        if match:
            # Extracting the document type and converting it to lowercase
            doc_type = match.group().split('>')[1].lower()
            return doc_type
        else:
            return None

    def print_ten_k_data(self):
        self.ten_ks_by_ticker = {}

        for ticker, filling_documents in self.filling_documents_by_ticker.items():
            self.ten_ks_by_ticker[ticker] = []
            for file_date, documents in filling_documents.items():
                for document in documents:
                    if self.get_document_type(document) == '10-k':
                        self.ten_ks_by_ticker[ticker].append({
                            'cik': self.cik_lookup.get(ticker, 'Unknown'),
                            'file': document,
                            'file_date': file_date})


            valid_entries = [entry for entry in self.ten_ks_by_ticker[ticker] if 'file_lemma' in entry]
            nlpOnFinancialStatments_helper.print_ten_k_data(valid_entries[:5], ['cik', 'file', 'file_date'])




    def remove_html_tags(self, text):
        text = BeautifulSoup(text, 'html.parser').get_text()
        
        return text


    def clean_text(self):
        """
        Cleans the text of 10-K filings by removing HTML tags and converting to lowercase.
        """
        for ticker, ten_ks in self.ten_ks_by_ticker.items():
            if not ten_ks:
                print(f"No 10-Ks found for ticker {ticker}. Skipping.")
                continue

            for ten_k in tqdm(ten_ks, desc=f'Cleaning {ticker} 10-Ks', unit='10-K'):
                text = ten_k.get('file', '').lower()
                if not text:
                    print(f"Missing text for ticker {ticker}. Skipping.")
                    continue

                ten_k['file_clean'] = self.remove_html_tags(text)

        print("Cleaned text for tickers:", self.ten_ks_by_ticker.keys())
        nlpOnFinancialStatments_helper.print_ten_k_data(
            self.ten_ks_by_ticker.get('AMZN', [])[:5], ['file_clean']
        )
        # print("State after clean_text:", self.ten_ks_by_ticker)




    def lemmatize_words(self):
        """
        Lemmatize words in the cleaned text of 10-K filings.
        """
        word_pattern = re.compile(r'\w+')

        for ticker, ten_ks in self.ten_ks_by_ticker.items():
            if not ten_ks:
                print(f"No cleaned 10-Ks found for ticker {ticker}. Skipping lemmatization.")
                continue

            for ten_k in tqdm(ten_ks, desc=f'Lemmatizing {ticker} 10-Ks', unit='10-K'):
                text = ten_k.get('file_clean', '')
                if not text:
                    print(f"Missing cleaned text for ticker {ticker}. Skipping.")
                    continue

                lemmatizer = WordNetLemmatizer()
                words = word_pattern.findall(text)
                ten_k['file_lemma'] = [lemmatizer.lemmatize(word, pos='v') for word in words]

        print("Lemmatized text for tickers:", self.ten_ks_by_ticker.keys())
        nlpOnFinancialStatments_helper.print_ten_k_data(
            [ten_k for ten_k in self.ten_ks_by_ticker.get('AMZN', []) if 'file_lemma' in ten_k][:5], 
            ['file_lemma']
        )
        # print("State after lemmatize_words:", self.ten_ks_by_ticker)



            
    def remove_stop_words(self):
        """
        Remove stop words from lemmatized words in 10-K filings.
        """
        # Get stop words
        english_stopwords = set(stopwords.words('english'))

        for ticker, ten_ks in self.ten_ks_by_ticker.items():
            if not ten_ks:
                print(f"No lemmatized 10-Ks found for ticker {ticker}. Skipping stop word removal.")
                continue

            for ten_k in tqdm(ten_ks, desc=f'Removing stop words for {ticker} 10-Ks', unit='10-K'):
                if 'file_lemma' not in ten_k or ten_k['file_lemma'] is None:
                    print(f"Missing lemmatized text for ticker {ticker}. Skipping.")
                    continue

                # Remove stop words
                ten_k['file_lemma'] = [word for word in ten_k['file_lemma'] if word not in english_stopwords]

        print("Stop words removed from tickers:", self.ten_ks_by_ticker.keys())
        nlpOnFinancialStatments_helper.print_ten_k_data(
            [ten_k for ten_k in self.ten_ks_by_ticker.get('AMZN', []) if 'file_lemma' in ten_k][:5], 
            ['file_lemma']
        )



    def run(self):
        self.get_data()
        # self.get_documents()
        # self.print_ten_k_data()
        # self.clean_text()
        # self.lemmatize_words()  
        # self.remove_stop_words()
        return self.rows

