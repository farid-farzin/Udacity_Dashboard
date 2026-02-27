import csv

class LoughranMcDonaldSentimentWordLists:
    def __init__(self):
        self.categories = {
            "positive": set(),
            "negative": set(),
            "uncertainty": set(),
            "litigious": set(),
            "strong_modal": set(),
            "weak_modal": set(),
            "constraining": set()
        }
        self.header_mapping = {
            "positive": "Positive",
            "negative": "Negative",
            "uncertainty": "Uncertainty",
            "litigious": "Litigious",
            "strong_modal": "Strong_Modal",
            "weak_modal": "Weak_Modal",
            "constraining": "Constraining"
        }
        self.load_word_lists()

    def load_word_lists(self):
        try:
            with open("data\\Loughran-McDonald_MasterDictionary_1993-2023.csv", "r", encoding="utf-8") as file:
                reader = csv.DictReader(file)
                print("CSV Headers:", reader.fieldnames)

                for row in reader:
                    word = row["Word"].strip().lower()
                    for category, column_name in self.header_mapping.items():
                        # Check for non-zero values in sentiment columns
                        if column_name in row and int(row[column_name]) != 0:
                            self.categories[category].add(word)

            # Debugging: Print counts for each category
            for category, words in self.categories.items():
                print(f"Loaded {len(words)} words into {category} category.")
        except FileNotFoundError:
            print("Sentiment word list file not found. Ensure the file path is correct.")
        except KeyError as e:
            print(f"KeyError: {e}. Check if the CSV columns match the expected column names.")
        except ValueError as e:
            print(f"ValueError: {e}. Ensure the column values can be converted to integers.")

