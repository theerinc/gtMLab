"""Downloads X Education Leads.csv into data/real/ (gitignored) and verifies it."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from src import real_data

dest = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data", "real", "Leads.csv")
real_data.download(dest)
print("saved", os.path.abspath(dest), "rows/cols/positives =", real_data.verify(dest))
