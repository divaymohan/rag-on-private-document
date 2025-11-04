#!/usr/bin/env python3
"""
Script to upload all sample data files to the RAG pipeline.
This script runs during Docker container initialization.
"""

import os
import sys
import requests
import time
from pathlib import Path

# Add the app directory to Python path
sys.path.insert(0, '/app')

def wait_for_server(url="http://localhost:8000", max_attempts=60, delay=3):
    """Wait for the server to be ready."""
    print(f"Waiting for server at {url}...")
    
    for attempt in range(max_attempts):
        try:
            response = requests.get(f"{url}/health", timeout=10)
            if response.status_code == 200:
                print("Server is ready!")
                return True
        except requests.exceptions.RequestException as e:
            print(f"Connection attempt failed: {e}")
        
        print(f"Attempt {attempt + 1}/{max_attempts}: Server not ready, waiting {delay}s...")
        time.sleep(delay)
    
    print("Server failed to start within the expected time")
    return False

def upload_sample_data():
    """Upload all PDF files from the sample_data directory."""
    sample_data_dir = Path("/app/sample_data")
    server_url = "http://localhost:8000"
    
    if not sample_data_dir.exists():
        print(f"Sample data directory not found: {sample_data_dir}")
        return False
    
    # Find all PDF files
    pdf_files = list(sample_data_dir.glob("*.pdf"))
    
    if not pdf_files:
        print("No PDF files found in sample_data directory")
        return False
    
    print(f"Found {len(pdf_files)} PDF files to upload:")
    for pdf_file in pdf_files:
        print(f"  - {pdf_file.name}")
    
    # Upload each file
    uploaded_count = 0
    failed_files = []
    
    for pdf_file in pdf_files:
        print(f"\nUploading {pdf_file.name}...")
        
        try:
            with open(pdf_file, 'rb') as f:
                files = {'file': (pdf_file.name, f, 'application/pdf')}
                response = requests.post(
                    f"{server_url}/documents/upload",
                    files=files,
                    timeout=120  # Increased timeout for large files
                )
                
                if response.status_code == 200:
                    result = response.json()
                    print(f"Success: {result.get('message', 'Uploaded successfully')}")
                    if 'chunk_count' in result:
                        print(f"  Created {result['chunk_count']} chunks")
                    uploaded_count += 1
                else:
                    error_msg = f"Error: {response.status_code} - {response.text}"
                    print(error_msg)
                    failed_files.append((pdf_file.name, error_msg))
                    
        except requests.exceptions.Timeout:
            error_msg = "Upload timeout - file may be too large"
            print(f"Exception: {error_msg}")
            failed_files.append((pdf_file.name, error_msg))
        except Exception as e:
            error_msg = f"Exception: {str(e)}"
            print(error_msg)
            failed_files.append((pdf_file.name, error_msg))
    
    print(f"\nUpload Summary:")
    print(f"  Total files: {len(pdf_files)}")
    print(f"  Successfully uploaded: {uploaded_count}")
    print(f"  Failed: {len(pdf_files) - uploaded_count}")
    
    if failed_files:
        print(f"\nFailed files:")
        for filename, error in failed_files:
            print(f"  - {filename}: {error}")
    
    return uploaded_count == len(pdf_files)

def main():
    """Main function to initialize and upload sample data."""
    print("RAG Pipeline Sample Data Uploader")
    print("=" * 50)
    
    # Wait for server to be ready
    if not wait_for_server():
        print("Failed to connect to server")
        sys.exit(1)
    
    # Upload sample data
    print("\nStarting sample data upload...")
    success = upload_sample_data()
    
    if success:
        print("\nAll sample data uploaded successfully!")
        
        # Show final document list
        try:
            response = requests.get("http://localhost:8000/documents", timeout=10)
            if response.status_code == 200:
                documents = response.json()
                print(f"\nFinal document count: {len(documents)}")
                for doc in documents:
                    print(f"  - {doc['title']} ({doc['chunk_count']} chunks)")
        except Exception as e:
            print(f"Warning: Could not fetch final document list: {e}")
    else:
        print("\nSome files failed to upload")
        sys.exit(1)

if __name__ == "__main__":
    main()
