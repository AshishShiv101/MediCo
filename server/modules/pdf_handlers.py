import os
import shutill
from fastapi import UploadFile
import tempfile

UPLOAD_DIR = "./uploaded_docs"

def save_uploaded_files(files:list[UploadFile])