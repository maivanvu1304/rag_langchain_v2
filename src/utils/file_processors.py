"""File processing utilities for different document formats."""

from __future__ import annotations

import io
from typing import List, Dict, Tuple
from pathlib import Path

import docx2txt
from pypdf import PdfReader
from markdown import markdown
from bs4 import BeautifulSoup
import fitz  # PyMuPDF
import pandas as pd
import tempfile
import os

# Optional imports for enhanced table extraction
try:
    import camelot
    CAMELOT_AVAILABLE = True
except ImportError:
    CAMELOT_AVAILABLE = False
    camelot = None


def _extract_tables_with_camelot(file_path: str) -> List[Dict]:
    """
    Extract tables using Camelot library for superior table detection.
    
    Args:
        file_path: Path to the PDF file
        
    Returns:
        List of table dictionaries with enhanced metadata
    """
    if not CAMELOT_AVAILABLE:
        return []
    
    try:
        # Extract tables using Camelot
        tables = camelot.read_pdf(file_path, pages='all', flavor='lattice')
        
        camelot_tables = []
        
        for i, table in enumerate(tables):
            # Get table data as DataFrame
            df = table.df
            
            # Clean the DataFrame
            if not df.empty:
                # Remove completely empty rows and columns
                df = df.dropna(how='all').dropna(axis=1, how='all')
                
                # Clean empty cells and whitespace
                df = df.applymap(lambda x: str(x).strip() if pd.notna(x) else '')
                
                # Remove rows where all cells are empty strings
                df = df[~(df == '').all(axis=1)]
                
                if not df.empty and len(df) > 1:  # At least header + 1 data row
                    # Use first row as header if it looks like headers
                    if len(df) > 1:
                        first_row = df.iloc[0].tolist()
                        if any(len(str(cell)) > 0 for cell in first_row):
                            df.columns = first_row
                            df = df.iloc[1:].reset_index(drop=True)
                    
                    table_dict = {
                        'page': table.page,
                        'table_index': i,
                        'data': df,
                        'bbox': table._bbox,  # Table bounding box
                        'accuracy': getattr(table, 'accuracy', 0.0),
                        'extraction_method': 'camelot_lattice',
                        'whitespace': getattr(table, 'whitespace', 0.0),
                        'order': getattr(table, 'order', i),
                    }
                    
                    camelot_tables.append(table_dict)
        
        # If lattice method doesn't find tables, try stream method
        if not camelot_tables:
            try:
                tables_stream = camelot.read_pdf(file_path, pages='all', flavor='stream')
                
                for i, table in enumerate(tables_stream):
                    df = table.df
                    
                    if not df.empty:
                        df = df.dropna(how='all').dropna(axis=1, how='all')
                        df = df.applymap(lambda x: str(x).strip() if pd.notna(x) else '')
                        df = df[~(df == '').all(axis=1)]
                        
                        if not df.empty and len(df) > 1:
                            if len(df) > 1:
                                first_row = df.iloc[0].tolist()
                                if any(len(str(cell)) > 0 for cell in first_row):
                                    df.columns = first_row
                                    df = df.iloc[1:].reset_index(drop=True)
                            
                            table_dict = {
                                'page': table.page,
                                'table_index': i,
                                'data': df,
                                'bbox': table._bbox,
                                'accuracy': getattr(table, 'accuracy', 0.0),
                                'extraction_method': 'camelot_stream',
                                'whitespace': getattr(table, 'whitespace', 0.0),
                                'order': getattr(table, 'order', i),
                            }
                            
                            camelot_tables.append(table_dict)
                            
            except Exception as e:
                print(f"Camelot stream method failed: {e}")
        
        return camelot_tables
        
    except Exception as e:
        print(f"Camelot table extraction failed: {e}")
        return []


def read_pdf_with_images(file_bytes: bytes, filename: str) -> Tuple[str, List[str], List[Dict]]:
    """Extract text, images, and tables from PDF using Camelot + PyMuPDF."""
    # Create images directory
    images_dir = Path("extracted_images")
    images_dir.mkdir(exist_ok=True)
    
    # Save PDF to temporary file for Camelot processing
    temp_pdf_path = None
    camelot_tables = []
    
    if CAMELOT_AVAILABLE:
        try:
            # Create temporary file for Camelot
            with tempfile.NamedTemporaryFile(delete=False, suffix='.pdf') as temp_file:
                temp_pdf_path = temp_file.name
                temp_file.write(file_bytes)
            
            # Extract tables with Camelot (superior table detection)
            camelot_tables = _extract_tables_with_camelot(temp_pdf_path)
            
        except Exception as e:
            print(f"Error with Camelot processing: {e}")
        finally:
            # Clean up temporary file
            if temp_pdf_path and os.path.exists(temp_pdf_path):
                try:
                    os.unlink(temp_pdf_path)
                except:
                    pass
    
    # Extract text and images using PyMuPDF
    doc = fitz.open(stream=file_bytes, filetype="pdf")
    texts = []
    image_paths = []
    tables_data = camelot_tables.copy()  # Start with Camelot tables
    
    for page_num in range(doc.page_count):
        page = doc[page_num]
        
        # If Camelot didn't find tables on this page, try PyMuPDF as fallback
        page_has_camelot_tables = any(t['page'] == page_num + 1 for t in camelot_tables)
        
        if not page_has_camelot_tables:
            # Fallback to PyMuPDF table extraction
            tables = page.find_tables()
            
            for table_index, table in enumerate(tables):
                try:
                    # Extract table data
                    table_data = table.extract()
                    if table_data and len(table_data) > 1:  # At least header + 1 row
                        # Create DataFrame
                        df = pd.DataFrame(table_data[1:], columns=table_data[0])
                        # Clean empty columns and rows
                        df = df.dropna(how='all').dropna(axis=1, how='all')
                        
                        if not df.empty:
                            table_dict = {
                                'page': page_num + 1,
                                'table_index': table_index,
                                'data': df,
                                'bbox': table.bbox,
                                'extraction_method': 'pymupdf_fallback',
                                'accuracy': 0.5,  # Lower confidence for fallback
                            }
                            tables_data.append(table_dict)
                            
                except Exception as e:
                    print(f"Error extracting table {table_index} from page {page_num + 1}: {e}")
        
        # Add table references to text
        page_tables = [t for t in tables_data if t['page'] == page_num + 1]
        for table_dict in page_tables:
            method = table_dict.get('extraction_method', 'unknown')
            accuracy = table_dict.get('accuracy', 0.0)
            texts.append(f"[Trang {page_num + 1}] Bảng {table_dict['table_index'] + 1}: {filename}_page{page_num + 1}_table{table_dict['table_index'] + 1} (Method: {method}, Accuracy: {accuracy:.1%})")
        
        # Extract text
        text = page.get_text()
        if text.strip():
            texts.append(f"[Trang {page_num + 1}]\n{text}")
        
        # Extract images
        image_list = page.get_images()
        for img_index, img in enumerate(image_list):
            # Get image data
            xref = img[0]
            pix = fitz.Pixmap(doc, xref)
            
            if pix.n - pix.alpha < 4:  # GRAY or RGB
                # Save image
                img_filename = f"{Path(filename).stem}_page{page_num + 1}_img{img_index + 1}.png"
                img_path = images_dir / img_filename
                pix.save(str(img_path))
                image_paths.append(str(img_path))
                
                # Add image reference to text
                texts.append(f"[Trang {page_num + 1}] Hình ảnh: {img_filename}")
            
            pix = None  # Free memory
    
    doc.close()
    
    # Sort tables by page and order for consistent processing
    tables_data.sort(key=lambda x: (x['page'], x.get('order', x['table_index'])))
    
    return "\n\n".join(texts), image_paths, tables_data


def read_pdf(file_bytes: bytes) -> str:
    """Fallback PDF reader using pypdf."""
    reader = PdfReader(io.BytesIO(file_bytes))
    texts = []
    for i, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""
        if text.strip():
            texts.append(f"[Trang {i}]\n{text}")
    return "\n".join(texts)


def read_docx(file_bytes: bytes) -> str:
    """Extract text from DOCX files."""
    with io.BytesIO(file_bytes) as f:
        return docx2txt.process(f) or ""


def read_md(file_bytes: bytes) -> str:
    """Extract text from Markdown files."""
    html = markdown(file_bytes.decode("utf-8", errors="ignore"))
    soup = BeautifulSoup(html, "html.parser")
    return soup.get_text("\n")


def read_txt(file_bytes: bytes) -> str:
    """Extract text from plain text files."""
    return file_bytes.decode("utf-8", errors="ignore")
