import os
import zipfile
import urllib.request

url = "https://storage.googleapis.com/kaggle-data-sets/3258/5337/bundle/archive.zip"
os.makedirs("dataset", exist_ok=True)

print("Downloading dataset...")
urllib.request.urlretrieve(url, "dataset/asl.zip")

with zipfile.ZipFile("dataset/asl.zip", 'r') as zip_ref:
    zip_ref.extractall("dataset")

print("Dataset ready")
