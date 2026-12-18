import runpy
from pathlib import Path

# Sentiment analysis is text classification; reuse that example.
runpy.run_path(str(Path(__file__).with_name("text_classification.py")), run_name="__main__")
