# ============================
# IMPORTS AND INITIALIZATION
# ============================
import logging
import helper.main as helper 
import helper.nlpOnFinancialStatments_helper as nlpOnFinancialStatments_helper
import numpy as np
import pandas as pd

import requests
from datetime import datetime
import matplotlib.pyplot as plt
import plotly.graph_objects as go
import io
import base64
from sec_api import QueryApi, ExtractorApi
from collections import defaultdict
import os
import time
import nltk
nltk.download('stopwords')
nltk.download('wordnet')
nltk.download('punkt')
from nltk.corpus import wordnet
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import WordNetLemmatizer

from helper.loughran_mcdonald_master_dictionary import LoughranMcDonaldSentimentWordLists
# from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics import jaccard_score
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.feature_extraction.text import CountVectorizer


import warnings
from sklearn.exceptions import UndefinedMetricWarning
from .data_bundle_extract import DataBundleExtract
from plotly.subplots import make_subplots
import alphalens as al  # Importing alphalens library


# Suppress UndefinedMetricWarning
warnings.filterwarnings("ignore", category=UndefinedMetricWarning)

# ============================
# CLASS: NlpOnFinancialStatements
# ============================
class NlpOnFinancialStatements:
    # ============================
    # INITIALIZATION
    # ============================ 
    def __init__(self):
        self.rows = []
        self.api_key = "7bd6b224e60760467209403c2bf10c9367f22b0050ffd73d3649405559abbf97"  # API key for the SEC API
        self.base_url = "https://www.sec.gov"
        self.headers = {'User-Agent': 'Quant/1.0 (farid.farzin@gmail.com)'}
        self.key_sections = ['1A', '7', '7A', '8']  # Specify the section IDs to extract
        # self.key_sections = ['1A']  # Specify the section IDs to extract
        self.tickers = ['AMZN', 'BMY', 'CNP', 'CVX', 'FL', 'FRT', 'HON']
        # self.tickers = ['AAPL']
        self.raw_filings_by_ticker = defaultdict(dict)
        self.output_dir = '10k_filings'  # Directory to save the text files
        os.makedirs(self.output_dir, exist_ok=True)
        self.extractor_api = ExtractorApi(self.api_key)
        self.query_api = QueryApi(self.api_key)
        self.api_rate_limit = 10  # Max requests per second
        self.last_api_call_time = time.time()
        self.stop_words = set(stopwords.words('english'))
        self.lemmatizer = WordNetLemmatizer()
        self.sentiment_word_lists = LoughranMcDonaldSentimentWordLists()
        self.dictionary_path = "data\Loughran-McDonald_MasterDictionary_1993-2023.csv"
        #Calculating Match Percentage
        self.expanded_dict = self.load_and_expand_sentiment_dictionary()
        
        self.vectorizer = TfidfVectorizer(
            vocabulary=self.expanded_dict.keys(),
            ngram_range=(1, 3),  # Extend to trigrams
            use_idf=True,
            smooth_idf=True,
            sublinear_tf=True,
            stop_words='english'  # Helps remove unnecessary words
        )
#===================================================================================================================================
#DOCUMENT COLLECTION
#===================================================================================================================================
#https://emergtex.atlassian.net/browse/AI4T-102
    def get_cik(self, ticker):
        url = "https://www.sec.gov/files/company_tickers.json"
        response = requests.get(url, headers=self.headers)
        response.raise_for_status()
        data = response.json()
        for entry in data.values():
            if entry['ticker'].upper() == ticker.upper():
                return str(entry['cik_str']).zfill(10)
        return None

    #=============================
    # Fetch all 10-K filing URLs for a given ticker
    #=============================
    def fetch_all_10k_urls(self, ticker):
        """
        Fetch all 10-K filing URLs for a given ticker.

        Parameters:
        - ticker: Stock ticker symbol.

        Returns:
        - A tuple of URLs and filing dates.
        """
        query = {
            "query": f"ticker:{ticker} AND formType:\"10-K\"",
            "from": "0",
            "size": "100",  # Fetch up to 100 filings; adjust if needed
            "sort": [{"filedAt": {"order": "desc"}}]
        }
        filings = self.query_api.get_filings(query)
        urls = []
        filing_dates = []
        if filings and 'filings' in filings:
            for filing in filings['filings']:
                if 'linkToFilingDetails' in filing and 'filedAt' in filing:
                    urls.append(filing['linkToFilingDetails'])
                    filing_dates.append(filing['filedAt'][:10])  # Extract date (YYYY-MM-DD)

        return urls, filing_dates

    #=============================
    # Extract and save a specific section from a filing
    #=============================
    def extract_and_save_section(self, filing_url, ticker, section_id, filing_date):
        """
        Extracts a specific section from a filing and saves it to a file.

        Parameters:
        - filing_url: URL of the filing.
        - ticker: The stock ticker symbol.
        - section_id: The section ID to extract (e.g., '1A', '7').
        - filing_date: The filing date in YYYY-MM-DD format.
        """
        self._respect_rate_limit()
        try:

            content = self.extractor_api.get_section(filing_url, section_id, "text")
            if content:
                section_name = f"Item {section_id}"
                filename = f"{ticker}_{section_name}_{filing_date}.txt"
                filepath = os.path.join(self.output_dir, filename)
                with open(filepath, 'w', encoding='utf-8') as file:
                    file.write(content)
                # print(f"Saved {section_name} for {ticker} (filed at {filing_date}) to {filename}")
            else:
                print(f"Section {section_id} not found in 10-K for {ticker}")
        except Exception as e:
            print(f"Error processing filing {filing_url}: {e}")

    #=============================
    # Process a single ticker
    
    def process_ticker(self, ticker):
        """
        Fetch and save specified sections from all 10-K filings for a given ticker.

        Parameters:
        - ticker: The stock ticker symbol.
        """
        # print(f"Fetching 10-K filings for {ticker}...")
        urls, filing_dates = self.fetch_all_10k_urls(ticker)
        # print(f"Fetched URLs: {urls}")
        # print(f"Filing Dates: {filing_dates}")

        if not urls:
            print(f"No 10-K filings found for {ticker}.")
            return

        for filing_url, filing_date in zip(urls, filing_dates):
            # print(f"Fetching sections for filing on {filing_date}")
            for section_id in self.key_sections:
                try:

                    self.extract_and_save_section(filing_url, ticker, section_id, filing_date)
                except Exception as e:
                    print(f"Skipping unsupported filing {filing_url}: {e}")

    #=============================
    # Get all 10-K filings for the specified tickers
    #=============================
    def get_document(self):
        for ticker in self.tickers:
            self.process_ticker(ticker)
            time.sleep(1)  # To respect SEC's rate limits

    #=============================
    # Respect API rate limit
    #=============================
    def _respect_rate_limit(self):
        current_time = time.time()
        elapsed_time = current_time - self.last_api_call_time
        if elapsed_time < 1 / self.api_rate_limit:
            time.sleep((1 / self.api_rate_limit) - elapsed_time)
        self.last_api_call_time = time.time()
##############################################################################################################
    # ============================
    # Document Parsing
    # ============================
    def load_and_expand_sentiment_dictionary(self):
        """
        Load and expand sentiment dictionary using Loughran-McDonald,
        and expand each category with synonyms.
        """
        # Define sentiment categories
        self.sentiments = [
            "positive", "negative", "uncertainty", "litigious", 
            "strong_modal", "weak_modal", "constraining"
        ]

        # Load dictionary and lowercase columns
        self.sentiment_df = pd.read_csv(self.dictionary_path)
        self.sentiment_df.columns = [col.lower() for col in self.sentiment_df.columns]

        # Keep only relevant columns and rows
        self.sentiment_df = self.sentiment_df[self.sentiments + ['word']]
        # Filter out rows with NaN in the 'word' column
        self.sentiment_df = self.sentiment_df[self.sentiment_df['word'].notna()]
        # Convert sentiment columns to boolean
        self.sentiment_df[self.sentiments] = self.sentiment_df[self.sentiments].astype(bool)
        # Filter out rows where all sentiment columns are False
        self.sentiment_df = self.sentiment_df[self.sentiment_df[self.sentiments].any(axis=1)]

        # Lemmatize and deduplicate
        self.sentiment_df['word'] = self.sentiment_df['word'].str.lower()  # Ensure words are lowercase
        # Apply lemmatization to each word in the 'word' column
        self.sentiment_df['word'] = self.sentiment_df['word'].apply(lambda x: self.lemmatizer.lemmatize(x) if isinstance(x, str) else x) 
        # Drop duplicates based on the 'word' column
        self.sentiment_df = self.sentiment_df.drop_duplicates('word')

        # Build expanded dictionary per category
        expanded_dict = {}
        for sentiment in self.sentiments:
            # Get words in current sentiment category
            category_words = self.sentiment_df[self.sentiment_df[sentiment]]['word'].tolist()
            # Filter out empty strings and None values
            expanded_dict[sentiment] = self.expand_with_synonyms(set(category_words))

        return expanded_dict

    #=============================
    # Expand words with synonyms using WordNet  
    #=============================
    def expand_with_synonyms(self, word_set):
        expanded_set = set(word_set)
        for word in word_set:
            for syn in wordnet.synsets(word):
                for lemma in syn.lemmas():
                    synonym = lemma.name().lower()
                    if synonym not in expanded_set and len(synonym) > 2:
                        expanded_set.add(synonym)
        
        # Add common financial terms for better matching
        financial_terms = ["investment", "credit", "debt", "interest", "liability", "equity", "liquidity", "capital"]
        expanded_set.update(financial_terms)

        return expanded_set
    
    #=============================
    #Text Normalization
    #=============================
    def normalize_text(self, filepath):
        with open(filepath, 'r', encoding='utf-8') as file:
            text = file.read()
        
        tokens = word_tokenize(text)
        processed_tokens = [
            # Lemmatize means reducing a word to its base or root form (lemma) 
            # while considering its context and part of speech.
            self.lemmatizer.lemmatize(word.lower())
            for word in tokens
            # Check if the word is alphabetic, not a stop word, and has more than 2 characters.  
            # Stopwords are common words (e.g., "the", "and", "is") that are typically 
            # removed during text preprocessing as they carry little meaningful information.
            if word.isalpha() and word.lower() not in self.stop_words and len(word) > 2
        ]
        return processed_tokens
        

    # ============================
    # SENTIMENT ANALYSIS
    # ============================
    def analyze_filing(self, filepath):
        # Normalize text and tokenize
        processed_tokens = self.normalize_text(filepath)

        # Extract the file metadata (ticker, item, and date) from the filename
        filename = os.path.basename(filepath)
        filename_parts = filename.split('_')
        ticker = filename_parts[0] if len(filename_parts) > 0 else "Unknown"
        item = filename_parts[1] if len(filename_parts) > 1 else "Unknown"
        date = self.extract_date(filepath)

        # Consolidate the data into a dictionary
        filing_analysis_result = {
            "Ticker": ticker,
            "Item": item,
            "Date": date,
            "tokens": processed_tokens,  # Include processed tokens in the consolidated data
        }

        return filing_analysis_result
    
    #=============================
    # Extract date from the filename
    #===============================
    def extract_date(self, filepath):
        filename = os.path.basename(filepath)
        # print(f"Processing filename: {filename}")
        filename_parts = filename.split('_')
        if len(filename_parts) < 3:
            print(f"Filename does not match expected format: {filename}")
            return "Unknown Date"
        raw_date = filename_parts[-1].split('.')[0]
        try:
            date = datetime.strptime(raw_date, "%Y-%m-%d").strftime("%Y-%m-%d")
        except ValueError:
            try:
                date = datetime.strptime(raw_date, "%Y%m%d").strftime("%Y-%m-%d")
            except ValueError:
                print(f"Invalid date format in filename: {raw_date}")
                return "Unknown Date"
        return date


    #=============================
    # Analyze all filings for a given ticker
    #=============================
    def analyze_all_filings(self):
        self.all_filings_analysis_data = []  # List to store all filings analysis data
        self.all_filinings_dates = [] # List to store all filing dates
        self.all_filinings_bags_of_words_matrix = [] 
        # Temporary storage for filings by ticker with dates
        temp_ticker_filings = defaultdict(list)

        # Collect all filings for the specified tickers
        for root, _, files in os.walk(self.output_dir):
            for file in files:
                filepath = os.path.join(root, file)
                # Extract section name from the file name
                section_name = file.split('_')[1] if len(file.split('_')) > 1 else "Unknown Section"
                # Check if the file is a 10-K filing
                filing_analysis_data = self.analyze_filing(filepath)
                filing_analysis_data["Section"] = section_name  # Add section name to the analysis data

                # Extract metadata
                ticker = filing_analysis_data.get("Ticker", "Unknown")
                tokens = filing_analysis_data.get("tokens", [])
                date = filing_analysis_data.get("Date", None)

                if ticker != "Unknown" and tokens and date is not None:
                    lemma_doc = ' '.join(tokens)
                    # Store lemma doc with its date for sorting later
                    temp_ticker_filings[ticker].append({
                        'date': date,
                        'section': section_name,
                        'tokens': tokens,
                        'lemma_doc': lemma_doc
                    })

            
        # Group by ticker AND sort by date
        self.ten_ks_by_ticker = defaultdict(list)


        for ticker, docs_with_dates in temp_ticker_filings.items():
            # Sort documents by date
            sorted_docs = sorted(docs_with_dates, key=lambda x: x['date'])
            # Keep date, section, tokens, and lemma_doc in final list, now in order
            self.ten_ks_by_ticker[ticker] = [
            {
                'date': item['date'],
                'section': item['section'],
                'tokens': item['tokens'],
                'lemma_doc': item['lemma_doc']
            }
            for item in sorted_docs
            ]

        
        
        self.get_bow_matrix()  


    #=============================
    # Bag of Words (BoW) Matrix 
    # The Bag of Words (BoW) model is a representation of text data where each document is represented as a vector of word counts.
    # In this model, the order of words is ignored, and only the frequency of each word is considered.
    # The output is a matrix where each row represents a document and each column represents a word.
    # The value in each cell is the count of that word in that document.
    # The BoW model is often used in natural language processing (NLP) tasks, such as text classification and sentiment analysis.
    #=============================
    def get_bow_matrix(self,):
        # Build sentiment BoW per ticker using sentiment_df from earlier
        self.sentiment_bow_ten_ks = {}
        self.sentiment_tfidf_ten_ks = {}

        for ticker, lemma_docs_with_dates in self.ten_ks_by_ticker.items():
            # sorted_dates = [doc['date'] for doc in lemma_docs_with_dates]
            self.sentiment_bow_ten_ks[ticker] = {}
            self.sentiment_tfidf_ten_ks[ticker] = {}


            # Extract lemma docs and dates grouped by section name
            sections = set(doc['section'] for doc in lemma_docs_with_dates)
            for section in sections:
                section_docs = [doc for doc in lemma_docs_with_dates if doc['section'] == section]
                lemma_docs = [doc['lemma_doc'] for doc in section_docs]
                dates = [doc['date'] for doc in section_docs]

                for sentiment in self.sentiments:  # e.g., ['positive', 'negative', ...]
                    # Get words in current sentiment category
                    sentiment_words = self.sentiment_df[self.sentiment_df[sentiment]]['word'].tolist()

                    #===========================
                    # Calculate Bag Of Words (BOW) matrix and the Jaccard similarities.
                    #==============================

                    # Filter vocabulary to only include sentiment-related words
                    vectorizer = CountVectorizer(vocabulary=sentiment_words)
                    

                    # Transform lemma docs into BoW for this sentiment
                    bow_matrix = vectorizer.fit_transform(lemma_docs).toarray()

                    # Save result with dates and section name
                    if section not in self.sentiment_bow_ten_ks[ticker]:
                        self.sentiment_bow_ten_ks[ticker][section] = {}
                    
                    if sentiment not in self.sentiment_bow_ten_ks[ticker][section]:
                        self.sentiment_bow_ten_ks[ticker][section][sentiment] = {
                            "dates": [],
                            "bow_matrix": []
                        }
                    
                    # Extend the list of dates for the current sentiment in the section
                    self.sentiment_bow_ten_ks[ticker][section][sentiment]["dates"].extend(dates)
                    self.sentiment_bow_ten_ks[ticker][section][sentiment]["bow_matrix"].extend(bow_matrix.tolist())

                    # # Print the bag of words output per ticker per section per sentiment per year
                    # print(f"Ticker: {ticker}, Section: {section}, Sentiment: {sentiment}")

                    jaccard_similarities = self.jaccard_similarity(bow_matrix)

                    # Add Jaccard similarities to the sentiment_bow_ten_ks structure
                    self.sentiment_bow_ten_ks[ticker][section][sentiment]["jaccard_similarities"] = jaccard_similarities
                    # # Print Jaccard similarity for the ticker, section, sentiment, and dates
                    # for i, date in enumerate(self.sentiment_bow_ten_ks[ticker][section][sentiment]["dates"][1:]):  # Skip the first date as it's for the first document
                    #     jaccard_similarity = self.sentiment_bow_ten_ks[ticker][section][sentiment]["jaccard_similarities"][i]
                    #     print(f"Ticker: {ticker}, Section: {section}, Sentiment: {sentiment}, Date: {date}, Jaccard Similarity: {jaccard_similarity}")

                    #====================================
                    # Calculate TFIDF and the Cosine Similarities.
                    #====================================

                    # Calculate TFIDF for the current sentiment
                    tfidf_matrix = self.get_tfidf(sentiment_words, lemma_docs)

                    # Save result with dates and section name
                    if section not in self.sentiment_tfidf_ten_ks[ticker]:
                        self.sentiment_tfidf_ten_ks[ticker][section] = {}
                    
                    if sentiment not in self.sentiment_tfidf_ten_ks[ticker][section]:
                        self.sentiment_tfidf_ten_ks[ticker][section][sentiment] = {
                            "dates": [],
                            "tfidf_matrix": []
                        }
                    # Extend the list of dates for the current sentiment in the section
                    self.sentiment_tfidf_ten_ks[ticker][section][sentiment]["dates"].extend(dates)
                    # Extend the list of tfidf_matrix for the current sentiment in the section
                    self.sentiment_tfidf_ten_ks[ticker][section][sentiment]["tfidf_matrix"].extend(tfidf_matrix.tolist())

                    cosine_similarities = self.get_cosine_similarity(tfidf_matrix)

                    
                    # Add Jaccard similarities to the sentiment_bow_ten_ks structure
                    self.sentiment_tfidf_ten_ks[ticker][section][sentiment]["cosine_similarities"] = cosine_similarities
                    



        # Create a single Plotly figure with hierarchical dropdown filters for tickers, sections, and sentiments
        self.plot_jaccard_similarities()

        self.plot_cosine_similarities()


    #=============================
    # Jaccard Similarity for neighboring documents
    # Jaccard similarity is a measure of similarity between two sets, defined as the size of the intersection divided by the size of the union of the sets.
    # It ranges from 0 to 1, where 0 means no similarity and 1 means identical sets.
    # The Jaccard similarity is calculated as follows:
    # J(A, B) = |A ∩ B| / |A ∪ B|
    # where A and B are the two sets being compared.
    #=============================
    def jaccard_similarity(self, bow_matrix):
        # # Calculate Jaccard similarities for neighboring documents
        jaccard_similarities = []  # Initialize the list to store Jaccard similarities
        for i in range(len(bow_matrix) - 1):
            doc1 = set(np.where(bow_matrix[i] > 0)[0])  # Get indices of non-zero elements
            doc2 = set(np.where(bow_matrix[i + 1] > 0)[0])  # Get indices of non-zero elements
            intersection = len(doc1.intersection(doc2))
            union = len(doc1.union(doc2))
            jaccard_similarity = intersection / union if union > 0 else 0
            jaccard_similarities.append(jaccard_similarity)  # Append the similarity to the list

        return jaccard_similarities


    #=============================
    # TF-IDF (Term Frequency-Inverse Document Frequency) is a numerical statistic that evaluates 
    # the importance of a word in a document relative to a collection of documents by balancing its
    #  frequency in the document and its rarity across all documents.
    # Term Frequency (TF): This measures how often a word appears in a document.
    # Inverse Document Frequency (IDF): This measures how unique or rare a word is across all documents.
    # TFIDF output is a matrix where each row represents a document and each column represents a word.
    # The value in each cell is the TFIDF score for that word in that document. 
    # The higher the score, the more important the word is in that document relative to the entire corpus.
    # The output is used for cosine similarity calculations.
    #=============================
    def get_tfidf(self, sentiment_words, docs):
        """
        Generate TFIDF values from documents for a certain sentiment

        Parameters
        ----------
        sentiment_words: Pandas Series
            Words that signify a certain sentiment
        docs : list of str
            List of documents used to generate bag of words

        Returns
        -------
        tfidf : 2-d Numpy Ndarray of float
            TFIDF sentiment for each document
            The first dimension is the document.
            The second dimension is the word.
        """
        
        # Convert sentiment_words to a list if it is a Pandas Series
        if isinstance(sentiment_words, pd.Series):
            sentiment_words = sentiment_words.tolist()

        # Initialize TfidfVectorizer with the given sentiment words
        vectorizer = TfidfVectorizer(vocabulary=sentiment_words)
        
        # Fit and transform the documents
        tfidf_matrix = vectorizer.fit_transform(docs).toarray()

        return tfidf_matrix
    
    
    #=============================
    # Cosine Similarity for neighboring documents
    # Cosine similarity is a measure of similarity between two non-zero vectors of an inner product space.
    # It is defined as the cosine of the angle between the two vectors.
    # The cosine similarity is calculated as the dot product of the vectors divided by the product of their magnitudes.
    # The cosine similarity ranges from -1 to 1, where 1 means the vectors are identical, 0 means they are orthogonal, and -1 means they are diametrically opposed.
    #=============================
    def get_cosine_similarity(self, tfidf_matrix):
        """
        Get cosine similarities for each neighboring TFIDF vector/document

        Parameters
        ----------
        tfidf : 2-d Numpy Ndarray of float
            TFIDF sentiment for each document
            The first dimension is the document.
            The second dimension is the word.

        Returns
        -------
        cosine_similarities : list of float
            Cosine similarities for neighboring documents
        """
        
        cosine_similarities = []

        # Calculate cosine similarity for each neighboring pair of TFIDF vectors
        for i in range(len(tfidf_matrix) - 1):
            similarity = cosine_similarity(tfidf_matrix[i].reshape(1, -1), tfidf_matrix[i + 1].reshape(1, -1))[0, 0]
            cosine_similarities.append(similarity)

        return cosine_similarities



    def plot_jaccard_similarities(self):
        fig = go.Figure()

        # Add traces for each combination of ticker, section, and sentiment
        for ticker, sections_data in self.sentiment_bow_ten_ks.items():
            for section, sentiments_data in sections_data.items():
                for sentiment, data in sentiments_data.items():
                    similarities = data.get("jaccard_similarities", [])
                    dates = data.get("dates", [])
                    if similarities:  # Only add trace if there are similarities for the sentiment
                        # Ensure dates and similarities have the same length
                        valid_length = min(len(dates), len(similarities))
                        fig.add_trace(go.Scatter(
                            x=dates[:valid_length],  # Slice dates to match similarities length
                            y=similarities[:valid_length],
                            mode='lines+markers',
                            name=f"{ticker} - {section} - {sentiment}",
                            visible=False  # Initially hide all traces
                        ))

        # Create hierarchical dropdown filters
        dropdown_buttons = []
        ticker_indices = defaultdict(list)
        section_indices = defaultdict(lambda: defaultdict(list))

        # Organize trace indices by ticker, section, and sentiment
        trace_index = 0
        for ticker, sections_data in self.sentiment_bow_ten_ks.items():
            for section, sentiments_data in sections_data.items():
                for sentiment in sentiments_data.keys():
                    ticker_indices[ticker].append(trace_index)
                    section_indices[ticker][section].append(trace_index)
                    trace_index += 1

        # Add ticker-level dropdown buttons
        for ticker in ticker_indices.keys():
            visibility = [False] * len(fig.data)
            for idx in ticker_indices[ticker]:
                visibility[idx] = True
            dropdown_buttons.append(dict(
                label=ticker,
                method="update",
                args=[{"visible": visibility},  # Update visibility
                        {"title": f"Jaccard Similarities for {ticker}"}]  # Update title
            ))

        # Add section-level dropdown buttons (nested under tickers)
        for ticker, sections_data in section_indices.items():
            for section, indices in sections_data.items():
                visibility = [False] * len(fig.data)
                for idx in indices:
                    visibility[idx] = True
                dropdown_buttons.append(dict(
                    label=f"{ticker} - {section}",
                    method="update",
                    args=[{"visible": visibility},  # Update visibility
                            {"title": f"Jaccard Similarities for {ticker} - {section}"}]  # Update title
                ))

        # Add sentiment-level dropdown buttons (nested under sections)
        for ticker, sections_data in self.sentiment_bow_ten_ks.items():
            for section, sentiments_data in sections_data.items():
                for sentiment, data in sentiments_data.items():
                    visibility = [False] * len(fig.data)
                    for idx, trace in enumerate(fig.data):
                        if trace.name == f"{ticker} - {section} - {sentiment}":
                            visibility[idx] = True
                    dropdown_buttons.append(dict(
                        label=f"{ticker} - {section} - {sentiment}",
                        method="update",
                        args=[{"visible": visibility},  # Update visibility
                                {"title": f"Jaccard Similarities for {ticker} - {section} - {sentiment}"}]  # Update title
                    ))

        # Add dropdown menu to the figure
        fig.update_layout(
            updatemenus=[
                dict(
                    active=0,
                    buttons=dropdown_buttons,
                    direction="down",
                    showactive=True,
                    x=0.5,
                    xanchor="center",
                    y=1.2,
                    yanchor="top"
                )
            ],
            title="Jaccard Similarities",
            xaxis_title="Year",
            yaxis_title="Jaccard Similarity",
            template="plotly_white"
        )

        # Set the first trace to be visible by default
        if fig.data:
            fig.data[0].visible = True

        # Add the Plotly figure to the HTML rows
        self.rows.append(helper.html_plotter(fig, include_plotlyjs=True, config={"scrollZoom": True}))
    
    def plot_cosine_similarities(self):
        fig = go.Figure()

        # Add traces for each combination of ticker, section, and sentiment
        for ticker, sections_data in self.sentiment_tfidf_ten_ks.items():
            for section, sentiments_data in sections_data.items():
                for sentiment, data in sentiments_data.items():
                    similarities = data.get("cosine_similarities", [])
                    dates = data.get("dates", [])
                    if similarities:  # Only add trace if there are similarities for the sentiment
                        # Ensure dates and similarities have the same length
                        valid_length = min(len(dates), len(similarities))
                        fig.add_trace(go.Scatter(
                            x=dates[:valid_length],  # Slice dates to match similarities length
                            y=similarities[:valid_length],
                            mode='lines+markers',
                            name=f"{ticker} - {section} - {sentiment}",
                            visible=False  # Initially hide all traces
                        ))

        # Create hierarchical dropdown filters
        dropdown_buttons = []
        ticker_indices = defaultdict(list)
        section_indices = defaultdict(lambda: defaultdict(list))

        # Organize trace indices by ticker, section, and sentiment
        trace_index = 0
        for ticker, sections_data in self.sentiment_tfidf_ten_ks.items():
            for section, sentiments_data in sections_data.items():
                for sentiment in sentiments_data.keys():
                    ticker_indices[ticker].append(trace_index)
                    section_indices[ticker][section].append(trace_index)
                    trace_index += 1

        # Add ticker-level dropdown buttons
        for ticker in ticker_indices.keys():
            visibility = [False] * len(fig.data)
            for idx in ticker_indices[ticker]:
                visibility[idx] = True
            dropdown_buttons.append(dict(
                label=ticker,
                method="update",
                args=[{"visible": visibility},  # Update visibility
                        {"title": f"Cosine Similarities for {ticker}"}]  # Update title
            ))

        # Add section-level dropdown buttons (nested under tickers)
        for ticker, sections_data in section_indices.items():
            for section, indices in sections_data.items():
                visibility = [False] * len(fig.data)
                for idx in indices:
                    visibility[idx] = True
                dropdown_buttons.append(dict(
                    label=f"{ticker} - {section}",
                    method="update",
                    args=[{"visible": visibility},  # Update visibility
                            {"title": f"Cosine Similarities for {ticker} - {section}"}]  # Update title
                ))

        # Add sentiment-level dropdown buttons (nested under sections)
        for ticker, sections_data in self.sentiment_tfidf_ten_ks.items():
            for section, sentiments_data in sections_data.items():
                for sentiment, data in sentiments_data.items():
                    visibility = [False] * len(fig.data)
                    for idx, trace in enumerate(fig.data):
                        if trace.name == f"{ticker} - {section} - {sentiment}":
                            visibility[idx] = True
                    dropdown_buttons.append(dict(
                        label=f"{ticker} - {section} - {sentiment}",
                        method="update",
                        args=[{"visible": visibility},  # Update visibility
                                {"title": f"Cosine Similarities for {ticker} - {section} - {sentiment}"}]  # Update title
                    ))

        # Add dropdown menu to the figure
        fig.update_layout(
            updatemenus=[
                dict(
                    active=0,
                    buttons=dropdown_buttons,
                    direction="down",
                    showactive=True,
                    x=0.5,
                    xanchor="center",
                    y=1.2,
                    yanchor="top"
                )
            ],
            title="Cosine Similarities",
            xaxis_title="Year",
            yaxis_title="Cosine Similarity",
            template="plotly_white"
        )

        # Set the first trace to be visible by default
        if fig.data:
            fig.data[0].visible = True

        # Add the Plotly figure to the HTML rows
        self.rows.append(helper.html_plotter(fig, include_plotlyjs=True, config={"scrollZoom": True}))
########################################################################################################################################################

    # ============================
    # PRICING DATA
    # ============================
    # amazonq-ignore-next-line
    def get_pricing_data(self):
        """
        Extract yearly pricing data from a CSV file.
        Returns a timezone-aware DataFrame with DatetimeIndex and tickers as columns.
        """
        csv_path = r"data\first_close_prices_with_date.csv"

        if os.path.exists(csv_path):
            try:
                # Load data
                pricing_data = pd.read_csv(csv_path)
            except (IOError, pd.errors.EmptyDataError) as e:
                self.rows.append(helper.html_header("Error Reading Pricing Data", 1))
                self.rows.append(helper.html_text(f"Error reading CSV file: {e}"))
                return None

            # Convert date column
            pricing_data['date'] = pd.to_datetime(pricing_data['date'], dayfirst=True, errors='coerce').dt.tz_localize('UTC')

            pricing_data['date'] = pd.DatetimeIndex(pricing_data['date']).year
            pricing_data['date'] = pd.to_datetime(pricing_data['date'], format='%Y')
            # Pivot
            yearly_pricing = pricing_data.pivot(index='date', columns='ticker', values='Adj_Close')

            # Sanity checks
            if yearly_pricing.empty:
                raise ValueError("Pricing data is empty after pivoting.")
            if yearly_pricing.columns.empty:
                raise ValueError("No tickers found in pricing data after pivot.")
            if len(yearly_pricing.index) == 0:
                raise ValueError("No dates found in pricing data after pivot.")

            # Optional: Show pivot table in HTML

            self.rows.append(helper.html_header("Pricing Data (Pivot Table by Year-Month-Day)", 1))
            self.rows.append(helper.html_table_text(yearly_pricing.reset_index()))

            return yearly_pricing
        else:
            self.rows.append(helper.html_header("Pricing Data Not Found", 1))
            self.rows.append(helper.html_text(f"File not found: {csv_path}"))
            return None
    

    #
    def alphalens_format(self):
        yearly_pricing = self.get_pricing_data()

        if yearly_pricing is None:
            raise ValueError("Pricing data is missing; cannot proceed with Alphalens analysis.")

        skipped_sentiments = []
        self.factor_data = {}  # Dictionary to store results by factor name

        # Collect all factor data into one long DataFrame
        cosine_similarities_df_dict = {'date': [], 'ticker': [], 'section': [], 'sentiment': [], 'value': []}

        for ticker, sections_data in self.sentiment_tfidf_ten_ks.items():
            for section, sentiments_data in sections_data.items():
                for sentiment, data in sentiments_data.items():
                    cosine_similarities = data.get("cosine_similarities", [])
                    dates = data.get("dates", [])[1:]  # Skip the first date
                    for date, value in zip(dates, cosine_similarities):
                        cosine_similarities_df_dict['ticker'].append(ticker)
                        cosine_similarities_df_dict['section'].append(section)
                        cosine_similarities_df_dict['sentiment'].append(sentiment)
                        cosine_similarities_df_dict['value'].append(value)
                        cosine_similarities_df_dict['date'].append(date)

        cosine_similarities_df = pd.DataFrame(cosine_similarities_df_dict)
        cosine_similarities_df['date'] = pd.DatetimeIndex(cosine_similarities_df['date']).year
        cosine_similarities_df['date'] = pd.to_datetime(cosine_similarities_df['date'], format='%Y')
        cosine_similarities_df.to_csv(f"debug/cosine_similarities_df.csv", index=False)

        cosine_similarities_grouped = cosine_similarities_df.groupby('section')

        for section, group in cosine_similarities_grouped:
            for sentiment in self.sentiments:
                try:
                    cs_df = group[(group['sentiment'] == sentiment)]
                    
                    # Skip if no data or insufficient data for this sentiment
                    if cs_df.empty or len(cs_df['ticker'].unique()) < 2:
                        print(f"Skipping {sentiment} for section {section}: insufficient data")
                        continue
                        
                    # Pivot to wide format (if needed)
                    cs_df_wide = cs_df.pivot(index='date', columns='ticker', values='value')
                    
                    # Skip if resulting pivot table doesn't have enough data
                    if cs_df_wide.shape[0] < 2 or cs_df_wide.shape[1] < 2:
                        print(f"Skipping {sentiment} for section {section}: pivot table too small")
                        continue

                    # Create a copy of yearly_pricing with only the tickers present in cs_df_wide
                    # This is the key fix - ensure we're working with the same set of tickers
                    yearly_pricing_subset = yearly_pricing[cs_df_wide.columns]
                    

                    # Convert to long format (MultiIndex)
                    cs_df_long = cs_df_wide.stack().to_frame(name='factor')
                    cs_df_long.index.names = ['date', 'asset']

                    # Use the subset of yearly_pricing that matches cs_df_wide columns
                    cs_df_filtered, prices_filtered = self.align_factor_and_pricing_data(yearly_pricing_subset, cs_df_long)
                    factor_series = cs_df_filtered['factor']

                    # Check if there is a mismatch between factor_series length and prices_filtered_df values
                    factor_series_length = len(factor_series)

                    # Count of valid forward return rows (those that have +1 day of price available)
                    last_valid_date = prices_filtered.index.max()
                    valid_factor_series = factor_series[factor_series.index.get_level_values("date") < last_valid_date]

                    # If mismatch, apply the fix
                    if len(valid_factor_series) != factor_series_length:
                        factor_series = valid_factor_series
                    
                    # Pass to Alphalens
                    data = al.utils.get_clean_factor_and_forward_returns(
                        factor_series,
                        prices_filtered,
                        quantiles=5,
                        bins=None,
                        periods=[1]
                    )

                    print(f"Data for section {section} and sentiment {sentiment}:")
                    print(data.head())

                    self.factor_data[sentiment] = data

                except Exception as e:
                    print(f"Error processing {sentiment} for section {section}: {e}")
                    skipped_sentiments.append(sentiment)

        self.unixt_factor_data = {
            factor: data.set_index(pd.MultiIndex.from_tuples(
                [(x.timestamp(), y) for x, y in data.index.values],
                names=['date', 'asset']))
            for factor, data in self.factor_data.items()}



        

    def align_factor_and_pricing_data(self, yearly_pricing, cs_df_long):
        try:
            # Ensure prices has correct index type
            yearly_pricing.index = pd.to_datetime(yearly_pricing.index)

            # First, ensure we're only using common assets between factor and pricing data
            common_assets = list(set(cs_df_long.index.get_level_values("asset")).intersection(set(yearly_pricing.columns)))
            
            # Filter both datasets to only include common assets
            cs_df_filtered = cs_df_long.loc[cs_df_long.index.get_level_values("asset").isin(common_assets)]
            prices_filtered = yearly_pricing[common_assets]  # This ensures same length

            # Double check date alignment
            common_dates = list(set(cs_df_filtered.index.get_level_values("date")).intersection(set(prices_filtered.index)))
            cs_df_filtered = cs_df_filtered.loc[cs_df_filtered.index.get_level_values("date").isin(common_dates)]
            prices_filtered = prices_filtered.loc[common_dates]
            
            return cs_df_filtered, prices_filtered
        except Exception as e:
            print(f"Error in align_factor_and_pricing_data: {e}")
            return None, None
        

    def compute_factor_returns(self, ):
        self.ls_factor_returns = pd.DataFrame()
        for factor_name, data in self.factor_data.items():
            # Compute factor returns using Alphalens
            # The return value from alphalens_format is a dictionary: {sentiment: DataFrame}
            # Each DataFrame is the output of al.utils.get_clean_factor_and_forward_returns
            # For each, compute factor returns and store in ls_factor_returns
            factor_returns_df = al.performance.factor_returns(data)
            if not factor_returns_df.empty and factor_returns_df.shape[1] > 0:
                self.ls_factor_returns[factor_name] = factor_returns_df.iloc[:, 0]
            else:
                self.ls_factor_returns[factor_name] = pd.Series(dtype=float)

        



    def plot_factor_returns(self, ):
        # Plot using Plotly for HTML embedding
        fig = go.Figure()
        for col in self.ls_factor_returns.columns:
            fig.add_trace(go.Scatter(
                x=self.ls_factor_returns.index,
                y=self.ls_factor_returns[col],
                mode='lines+markers',
                name=col
            ))
        fig.update_layout(
            title="Factor Returns Over Time",
            xaxis_title="Date",
            yaxis_title="Factor Return",
            template="plotly_white"
        )
        self.rows.append(helper.html_plotter(fig, include_plotlyjs=True, config={"scrollZoom": True}))

    def plot_mean_return_by_quantile(self, ):
        # Prepare DataFrame for mean return by quantile (basis points per day)
        qr_factor_returns = pd.DataFrame()

        for factor_name, data in self.unixt_factor_data.items():
            if data is not None and not data.empty:
                # Skip if data has no valid quantile values
                try:
                    mean_ret_tuple = al.performance.mean_return_by_quantile(data)
                    if mean_ret_tuple is not None and len(mean_ret_tuple) > 0:
                        mean_ret = mean_ret_tuple[0]
                        if mean_ret is not None and not mean_ret.empty:
                            qr_factor_returns[factor_name] = mean_ret.iloc[:, 0]
                except ValueError as e:
                    # Skip if mean_return_by_quantile fails due to empty data
                    print(f"Skipping {factor_name} in plot_mean_return_by_quantile due to error: {e}")
                    continue
        # Convert to basis points
        qr_factor_returns = 10000 * qr_factor_returns

        # Plot using Plotly for HTML embedding
        n_factors = qr_factor_returns.shape[1]
        n_cols = 3
        n_rows = (n_factors + n_cols - 1) // n_cols

        # If there are no factors to plot, skip plotting
        if n_factors == 0 or n_rows == 0:
            self.rows.append(helper.html_text("No mean return by quantile data available to plot."))
            return

        fig = make_subplots(rows=n_rows, cols=n_cols, subplot_titles=qr_factor_returns.columns)

        for i, col in enumerate(qr_factor_returns.columns):
            row = i // n_cols + 1
            col_idx = i % n_cols + 1
            fig.add_trace(
                go.Bar(
                    x=qr_factor_returns.index.astype(str),
                    y=qr_factor_returns[col],
                    name=col
                ),
                row=row,
                col=col_idx
            )

        fig.update_layout(
            height=300 * n_rows,
            width=400 * n_cols,
            title_text="Mean Return by Quantile (bps/day)",
            showlegend=False
        )

        self.rows.append(helper.html_plotter(fig, include_plotlyjs=True, config={"scrollZoom": True}))


    def plot_factor_rank_autocorrelation(self, ):
        ls_FRA = pd.DataFrame()
        for factor, data in self.unixt_factor_data.items():
            # Ensure the date level is a DatetimeIndex with frequency set
            if isinstance(data.index, pd.MultiIndex):
                date_level = data.index.get_level_values("date")
                if not isinstance(date_level, pd.DatetimeIndex):
                    date_level = pd.to_datetime(date_level)
                # Try to infer frequency if not set
                if date_level.freq is None:
                    try:
                        date_level = pd.DatetimeIndex(date_level).to_period('A').to_timestamp()
                    except Exception:
                        pass
                # Rebuild MultiIndex with updated date level
                new_index = pd.MultiIndex.from_arrays(
                    [date_level, data.index.get_level_values("asset")],
                    names=["date", "asset"]
                )
                data = data.copy()
                data.index = new_index
            # Drop duplicate (date, asset) index entries to avoid ValueError in Alphalens
            data = data[~data.index.duplicated(keep='first')]
            ls_FRA[factor] = al.performance.factor_rank_autocorrelation(data)
        fig = go.Figure()
        for col in ls_FRA.columns:
            fig.add_trace(go.Scatter(
                x=ls_FRA.index,
                y=ls_FRA[col],
                mode='lines+markers',
                name=col
            ))
        fig.update_layout(
            title="Factor Rank Autocorrelation",
            xaxis_title="date",
            yaxis_title="Factor Rank Autocorrelation",
            template="plotly_white"
        )
        self.rows.append(helper.html_plotter(fig, include_plotlyjs=True, config={"scrollZoom": True}))


    def print_sharpe_ratio(self, ):
        daily_annualization_factor = np.sqrt(252)
        sharpe_ratios = (daily_annualization_factor * self.ls_factor_returns.mean() / self.ls_factor_returns.std()).round(2)
        sharpe_html = "<b>Sharpe Ratios of Alphas:</b><br>" + "<br>".join(
            f"{factor}: {sharpe}" for factor, sharpe in sharpe_ratios.items()
        )
        self.rows.append(helper.html_text(sharpe_html))




    def run(self):
        self.get_document()
        self.analyze_all_filings()
        self.alphalens_format()
        self.compute_factor_returns()
        self.plot_factor_returns()
        self.plot_mean_return_by_quantile()   
        self.plot_factor_rank_autocorrelation()  
        self.print_sharpe_ratio()  

        return self.rows

