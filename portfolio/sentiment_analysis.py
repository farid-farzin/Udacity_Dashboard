import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'helper')))
import helper.main as helper
import helper.nlpOnFinancialStatments_helper as nlpOnFinancialStatments_helper
import numpy as np
import pandas as pd
import pickle
import pprint
import csv
import ast
from yahoo_fin import news
import requests
import re
from datetime import datetime
import matplotlib.pyplot as plt
import plotly.tools as tls
import plotly.graph_objects as go
import io
import base64
from tqdm import tqdm
from sec_api import QueryApi, ExtractorApi
from ixbrlparse import IXBRL
from collections import defaultdict
from io import BytesIO
import os
from selenium import webdriver
from selenium.webdriver.chrome.options import Options
from bs4 import BeautifulSoup
import time
import nltk

# Download necessary NLTK resources
nltk.download('stopwords')
nltk.download('wordnet')
nltk.download('punkt')

from nltk.corpus import wordnet
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import WordNetLemmatizer

from helper.loughran_mcdonald_master_dictionary import LoughranMcDonaldSentimentWordLists
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics import jaccard_score
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.feature_extraction.text import TfidfVectorizer

import warnings
from sklearn.exceptions import UndefinedMetricWarning

# Suppress UndefinedMetricWarning
warnings.filterwarnings("ignore", category=UndefinedMetricWarning)


class NlpOnFinancialStatements:
    def __init__(self):
        self.rows = []
        self.api_key = "7bd6b224e60760467209403c2bf10c9367f22b0050ffd73d3649405559abbf97"  # Replace with your actual SEC API key
        self.base_url = "https://www.sec.gov"
        self.headers = {'User-Agent': 'Quant/1.0 (farid.farzin@gmail.com)'}
        self.key_sections = ['1A', '7', '7A', '8']  # Specify the section IDs to extract
        self.tickers = ['AMZN']  # Specify the stock tickers to analyze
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
        self.dictionary_path = "data/Loughran-McDonald_MasterDictionary_1993-2023.csv"  # Path to sentiment dictionary
        self.expanded_dict = self.load_and_expand_dictionary()

        # Initialize TF-IDF Vectorizer
        self.vectorizer = TfidfVectorizer(
            vocabulary=self.expanded_dict.keys(),
            ngram_range=(1, 3),  # Extend to trigrams
            use_idf=True,
            smooth_idf=True,
            sublinear_tf=True,
            stop_words='english'
        )

    def get_cik(self, ticker):
        """Fetch CIK for a given ticker from SEC."""
        url = "https://www.sec.gov/files/company_tickers.json"
        response = requests.get(url, headers=self.headers)
        response.raise_for_status()
        data = response.json()
        for entry in data.values():
            if entry['ticker'].upper() == ticker.upper():
                return str(entry['cik_str']).zfill(10)
        return None

    def fetch_all_10k_urls(self, ticker):
        """Fetch all 10-K filing URLs for a given ticker."""
        query = {
            "query": f"ticker:{ticker} AND formType:\"10-K\"",
            "from": "0",
            "size": "100",  # Fetch up to 100 filings; adjust if needed
            "sort": [{"filedAt": {"order": "desc"}}]
        }
        filings = self.query_api.get_filings(query)
        urls, filing_dates = [], []
        if filings and 'filings' in filings:
            for filing in filings['filings']:
                if 'linkToFilingDetails' in filing and 'filedAt' in filing:
                    urls.append(filing['linkToFilingDetails'])
                    filing_dates.append(filing['filedAt'][:10])  # Extract date (YYYY-MM-DD)
        return urls, filing_dates

    def extract_and_save_section(self, filing_url, ticker, section_id, filing_date):
        """Extract a specific section from a filing and save it to a file."""
        self._respect_rate_limit()
        try:
            content = self.extractor_api.get_section(filing_url, section_id, "text")
            if content:
                section_name = f"Item {section_id}"
                filename = f"{ticker}_{section_name}_{filing_date}.txt"
                filepath = os.path.join(self.output_dir, filename)
                with open(filepath, 'w', encoding='utf-8') as file:
                    file.write(content)
            else:
                print(f"Section {section_id} not found in 10-K for {ticker}")
        except Exception as e:
            print(f"Error processing filing {filing_url}: {e}")

    def process_ticker(self, ticker):
        """Fetch and save specified sections from all 10-K filings for a given ticker."""
        urls, filing_dates = self.fetch_all_10k_urls(ticker)
        if not urls:
            print(f"No 10-K filings found for {ticker}.")
            return

        for filing_url, filing_date in zip(urls, filing_dates):
            for section_id in self.key_sections:
                try:
                    self.extract_and_save_section(filing_url, ticker, section_id, filing_date)
                except Exception as e:
                    print(f"Skipping unsupported filing {filing_url}: {e}")

    def get_document(self):
        """Process all tickers to fetch and analyze documents."""
        for ticker in self.tickers:
            self.process_ticker(ticker)
            time.sleep(1)  # To respect SEC's rate limits

    def _respect_rate_limit(self):
        """Respect API rate limits."""
        current_time = time.time()
        elapsed_time = current_time - self.last_api_call_time
        if elapsed_time < 1 / self.api_rate_limit:
            time.sleep((1 / self.api_rate_limit) - elapsed_time)
        self.last_api_call_time = time.time()

    def load_and_expand_dictionary(self):
        """Load sentiment dictionary and expand it with synonyms."""
        df = pd.read_csv(self.dictionary_path)
        categories = [
            "Positive", "Negative", "Uncertainty", "Litigious",
            "Strong_Modal", "Weak_Modal", "Constraining"
        ]
        expanded_dict = {}
        for category in categories:
            words = df[df[category] > 0]["Word"].str.lower().tolist()
            expanded_dict[category.lower()] = self.expand_with_synonyms(set(words))
        return expanded_dict

    def expand_with_synonyms(self, word_set):
        """Expand a word set with synonyms using WordNet."""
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

    def analyze_filing(self, filepath):
        """Analyze a single filing for sentiment and generate consolidated data."""
        with open(filepath, 'r', encoding='utf-8') as file:
            text = file.read()

        tokens = word_tokenize(text)
        processed_tokens = [
            self.lemmatizer.lemmatize(word.lower())
            for word in tokens
            if word.isalpha() and word.lower() not in self.stop_words and len(word) > 2
        ]

        sentiment_counts = defaultdict(int)
        sentiment_details = []

        for token in processed_tokens:
            for category, words in self.expanded_dict.items():
                if token in words:
                    sentiment_counts[category] += 1
                    sentiment_details.append({"Word": token, "Category": category})

        all_sentiment_words = sum([list(words) for words in self.expanded_dict.values()], [])
        matched_tokens = [token for token in processed_tokens if token in all_sentiment_words]
        unmatched_tokens = [token for token in processed_tokens if token not in matched_tokens]

        match_percentage = (len(matched_tokens) / len(processed_tokens) * 100) if processed_tokens else 0

        print(f"Match Percentage: {match_percentage:.2f}%")

        # Generate bag-of-words DataFrame if tokens exist
        bag_of_words = None
        bag_of_words_df = None
        if processed_tokens:
            bow = self.vectorizer.fit_transform([' '.join(processed_tokens)]).toarray()
            bag_of_words = bow
            bag_of_words_df = pd.DataFrame(bow, columns=self.expanded_dict.keys())

        # Extract file metadata
        filename = os.path.basename(filepath)
        filename_parts = filename.split('_')
        ticker = filename_parts[0] if len(filename_parts) > 0 else "Unknown"
        item = filename_parts[1] if len(filename_parts) > 1 else "Unknown"
        date = self.extract_date(filepath)

        # Create a consolidated dictionary for this filing
        consolidated_data = {
            "Ticker": ticker,
            "Item": item,
            "Date": date,
            **{category: sentiment_counts.get(category, 0) for category in self.expanded_dict.keys()},
            "tokens": processed_tokens  # Include processed tokens in the consolidated data
        }

        # Add bag-of-words columns if bag_of_words_df exists
        if bag_of_words_df is not None:
            for col in bag_of_words_df.columns:
                consolidated_data[col] = bag_of_words_df[col].iloc[0]

        return consolidated_data

    def extract_date(self, filepath):
        """Extract date from the filename."""
        filename = os.path.basename(filepath)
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

    def analyze_all_filings(self):
        """Analyze all filings in the output directory."""
        all_consolidated_data = []
        dates = []
        bag_of_words_matrix = []

        for root, _, files in os.walk(self.output_dir):
            for file in files:
                filepath = os.path.join(root, file)
                consolidated_data = self.analyze_filing(filepath)

                # Append consolidated data for this filing
                all_consolidated_data.append(consolidated_data)

                # Collect dates and bag-of-words matrix for similarity analysis
                dates.append(self.extract_date(filepath))
                if 'tokens' in consolidated_data:
                    bow = self.vectorizer.fit_transform([' '.join(consolidated_data['tokens'])]).toarray()
                    bag_of_words_matrix.append(bow[0])

        # Create a single DataFrame for all filings
        consolidated_df = pd.DataFrame(all_consolidated_data)

        # Print the consolidated table
        print("Sentiment Analysis for All Filings:")
        print(consolidated_df)

        # Compute cosine similarities if bag_of_words_matrix exists
        if bag_of_words_matrix:
            bag_of_words_matrix = np.array(bag_of_words_matrix)
            categories = list(self.expanded_dict.keys())

            # Compute Cosine similarities for each category
            cosine_similarities = self.get_cosine_similarity_per_category(bag_of_words_matrix, categories)

            # Plot similarities per sentiment category
            self.plot_similarity_per_category(cosine_similarities, dates, "Cosine Similarities for Sentiments")

            # Compute Jaccard similarities for each sentiment category
            jaccard_similarities = self.get_jaccard_similarity(bag_of_words_matrix)

            # Generate Plotly figure for Jaccard similarities
            jaccard_fig = self.plot_jaccard_similarities(jaccard_similarities, dates[1:], "Jaccard Similarities for Neighboring Filings")

            # Pass the Plotly figure to html_plotter
            jaccard_plot_row = helper.html_plotter(jaccard_fig, include_plotlyjs=True)
            self.rows.append(jaccard_plot_row)

        return consolidated_df

    def get_cosine_similarity_per_category(self, bag_of_words_matrix, categories):
        """Compute cosine similarity for each sentiment category."""
        cosine_similarities = {category: [] for category in categories}

        for i in range(len(bag_of_words_matrix) - 1):
            for j, category in enumerate(categories):
                vector1 = bag_of_words_matrix[i, j]
                vector2 = bag_of_words_matrix[i + 1, j]

                # Skip if both vectors are zero (avoid division errors)
                if np.linalg.norm(vector1) == 0 or np.linalg.norm(vector2) == 0:
                    similarity = np.nan  # Mark missing similarities as NaN
                else:
                    similarity = cosine_similarity(vector1.reshape(1, -1), vector2.reshape(1, -1))[0][0]

                cosine_similarities[category].append(similarity)

        return cosine_similarities

    def plot_similarity_per_category(self, similarities, dates, title):
        """Plot cosine similarities for each sentiment category over time."""
        fig, ax = plt.subplots(figsize=(12, 6))
        for category, values in similarities.items():
            values = [0 if np.isnan(v) else v for v in values]  # Replace NaN with zero
            ax.plot(dates[1:], values, label=category)

        ax.set_title(title)
        ax.set_xlabel("Date")
        ax.set_ylabel("Similarity")
        ax.legend()
        ax.grid(True)
        ax.set_xticks(dates[1:])
        ax.set_xticklabels(dates[1:], rotation=45, ha="right")
        plt.tight_layout()

        # Save and encode the plot
        buf = io.BytesIO()
        plt.savefig(buf, format='png')
        buf.seek(0)
        data = base64.b64encode(buf.getbuffer()).decode('ascii')
        plt.close(fig)
        self.rows.append(helper.html_image(data))

    def get_jaccard_similarity(self, bag_of_words_matrix):
        """Compute Jaccard similarity for neighboring documents."""
        jaccard_similarities = {category: [] for category in self.expanded_dict.keys()}
        boolean_matrix = bag_of_words_matrix.astype(bool)

        for i in range(len(boolean_matrix) - 1):
            for category, words in self.expanded_dict.items():
                category_columns = [self.vectorizer.vocabulary_[word] for word in words if word in self.vectorizer.vocabulary_]
                if not category_columns:
                    continue

                current_row = boolean_matrix[i, category_columns]
                next_row = boolean_matrix[i + 1, category_columns]

                if not current_row.any() and not next_row.any():
                    jaccard_similarities[category].append(0.0)
                    continue

                similarity = jaccard_score(current_row, next_row, zero_division=0.0)
                jaccard_similarities[category].append(similarity)

        return jaccard_similarities

    def plot_jaccard_similarities(self, jaccard_similarities, dates, title):
        """Generate a Plotly figure for Jaccard similarities."""
        fig = go.Figure()

        for category, similarities in jaccard_similarities.items():
            if similarities:
                fig.add_trace(go.Scatter(
                    x=dates,
                    y=similarities,
                    mode='lines+markers',
                    name=category,
                    line=dict(width=2)
                ))

        fig.update_layout(
            title=title,
            xaxis_title="Date",
            yaxis_title="Jaccard Similarity",
            xaxis=dict(tickangle=45),
            template="plotly_white"
        )

        return fig

    def get_tfidf(self, sentiment_words, docs):
        """Generate TF-IDF values from documents for a certain sentiment."""
        if isinstance(sentiment_words, pd.Series):
            sentiment_words = sentiment_words.tolist()

        vectorizer = TfidfVectorizer(vocabulary=sentiment_words)
        tfidf_matrix = vectorizer.fit_transform(docs).toarray()
        return tfidf_matrix

    def run(self):
        """Run the analysis pipeline."""
        self.get_document()
        self.analyze_all_filings()
        return self.rows


if __name__ == "__main__":
    # Instantiate and run the analysis
    analyzer = NlpOnFinancialStatements()
    results = analyzer.run()

    # Optionally save results to a file for sharing
    with open("output_results.pkl", "wb") as f:
        pickle.dump(results, f)

    print("Analysis complete. Results saved to 'output_results.pkl'.")