import requests
import os

Data_dir = os.path.dirname(__file__)
filename = os.path.join(Data_dir, "ESL_MPRA_Zenodo.zip")
url = "https://zenodo.org/records/24407196/files/skoplik/ESL_MPRA_2025-v2.0.1.zip?download=1"

response = requests.get(url, stream=True, timeout=600)
response.raise_for_status()

with open(filename, "wb") as f:
    for chunk in response.iter_content(chunk_size=1024 * 1024):
        if chunk:
            f.write(chunk)
