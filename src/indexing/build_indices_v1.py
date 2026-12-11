from flask import Flask, render_template, request, jsonify
from groq import Groq
import json
import os
import shutil
from langchain_community.document_loaders import DirectoryLoader
from langchain.docstore.document import Document
from langchain.text_splitter import RecursiveCharacterTextSplitter

from langchain_chroma import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings

from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain.llms.base import LLM
import stanza
from langchain.embeddings.base import Embeddings

from langchain_huggingface import HuggingFaceEmbeddings
from arabic_reshaper import reshape
from bidi.algorithm import get_display
from langchain_community.document_loaders import PyMuPDFLoader
from langchain.schema import Document
from langchain_community.document_loaders import CSVLoader
from sentence_transformers import SentenceTransformer
model = SentenceTransformer("paraphrase-multilingual-MiniLM-L12-v2")
load_dotenv()  # charge le fichier .env
app = Flask(__name__)
apikey = os.getenv("GROQ_API_KEY")
client = Groq(api_key=apikey)
# -----------------------------
# 1)  إعداد Stanza للعربية
# -----------------------------
stanza.download("ar")   # تحميل النموذج مرة واحدة
#nlp = stanza.Pipeline("ar")  # المعالج اللغوي العربي
nlp = stanza.Pipeline(
    "ar",
    processors="tokenize,lemma,pos",
    tokenize_pretokenized=False,
    use_gpu=False,
    verbose=False
    
)
import re

def clean_arabic(text):
    text = unicodedata.normalize("NFKC", text)
   # text = re.sub(r'[^\u0600-\u06FF\s]', ' ', text)  # فقط عربي
    #text = re.sub(r'\s+', ' ', text)
    return text.strip()

import unicodedata

def normalize_arabic(text):
    text = unicodedata.normalize("NFKC", text)
    return text
# -----------------------------
# 2)  إعداد GROQ LLM
# -----------------------------
llm = ChatGroq(
    model="llama-3.1-8b-instant",
    temperature=0.7
)
#CHROMA_PATH = "dbpsy"
#CHROMA_PATH = "dbpsympnet"
#CHROMA_PATH = "dbpsye5large"
#CHROMA_PATH = "dbpsyarabert"
#CHROMA_PATH = "dbpsycamel"
#CHROMA_PATH = "chifaaminillm"
#CHROMA_PATH = "chifaampnet"
CHROMA_PATH = "chifaae5large"
#DATA_PATH = "data"
DATA_PATH =r"chifaa\a2"

# =========================
# CONFIGURATION
# =========================

#PDF_PATH = "book.pdf"  # مسار ملف PDF
TESSERACT_PATH = r"C:\Program Files\Tesseract-OCR\tesseract.exe"
POPPLER_PATH = r"C:\poppler\Library\bin"
COLLECTION_NAME = "psychologie"
#CHROMA_PATH = "chroma"

# ====== إعداد الكتاب الجديد ======
#PDF_PATH = "data/book1.pdf"
#BOOK_TITLE = "اضطرابات النطق والكلام"
CATEGORY = "اضطرابات"   # اضطرابات | تشخيص | علاج
# ================================

# =========================
# IMPORTS
# =========================

from pdf2image import convert_from_path
import pytesseract
import chromadb
from chromadb.utils import embedding_functions
from chromadb import PersistentClient
# =========================
# OCR CONFIG
# =========================
documents = []
pytesseract.pytesseract.tesseract_cmd = TESSERACT_PATH
def display_arabic(text):
    """ ✅ إعادة تشكيل النص العربي لبيئة Windows فقط """
    return get_display(reshape(text))
# -----------------------------
# 3)  تنظيف + تحليل النص العربي
# -----------------------------
def preprocess_arabic(text: str) -> str:
    return text


# -----------------------------
# 4)  تحميل الملفات CSV
# -----------------------------
import re
import pytesseract
from PIL import Image

# ⚠️ À adapter si Tesseract n'est pas dans le PATH (Windows)
# pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"


def ocr_image(image_path):
    """
    OCR d'une image (arabe + anglais)
    """
    img = Image.open(image_path)

    text = pytesseract.image_to_string(
        img,
        lang="ara+eng",
        config="--oem 1 --psm 6"
    )

    return text


def extract_author(text):
    """
    Extraction du nom de l'auteur depuis un texte OCR
    """
    if not text or len(text.strip()) < 20:
        return "Unknown"

    # Nettoyage du texte OCR
    text = text.replace("\n", " ")
    text = re.sub(r"\s{2,}", " ", text)

    patterns = [
        # Arabe (robuste aux erreurs OCR)
        r"(?:تأ\s*ليف|تأليف|إعداد|المؤلف|بقلم)\s*[:\-]?\s*([^\d،,.]{3,60})",
        # Français / Anglais
        r"(?:auteur|author|by)\s*[:\-]?\s*([A-Za-zÀ-ÿ\s]{3,60})"
    ]

    for p in patterns:
        match = re.search(p, text, re.IGNORECASE)
        if match:
            return match.group(1).strip()

    return "Unknown"


def extract_author_from_image(image_path):
    """
    Pipeline complet : image → OCR → auteur
    """
    text = ocr_image(image_path)
    author = extract_author(text)
    return author


# ✅ EXEMPLE D'UTILISATION

def filename_to_title(filename):
    name = os.path.splitext(filename)[0]
    name = name.replace("_", " ")
    return name
# =========================
# 3️⃣ NETTOYAGE TEXTE
# =========================

def clean_textocr(text):
    text = text.replace("\n", " ")
    while "  " in text:
        text = text.replace("  ", " ")
    return text.strip()   
def load_documents():
    for file in os.listdir(DATA_PATH):
        file_path = os.path.join(DATA_PATH, file)
        documents.clear()
        if not documents:
            print("La liste est vide")
        if file.endswith(".pdf"):
            #loader = PyMuPDFLoader(file_path)
            print("📄 Chargement du PDF...")
            pages = convert_from_path(
            file_path,
            dpi=300,
            poppler_path=POPPLER_PATH
            )
            print(f"✅ {len(pages)} pages chargées avec succès")
            print("🖨️ OCR en cours...")

            full_text = ""

            for i, page in enumerate(pages):
                
                text = pytesseract.image_to_string(page, lang="ara")
                #if text.strip():
                    #full_text += f"\n--- صفحة {i+1} ---\n{text}"
                full_text = clean_textocr(text)
                if i == 0:
                    AUTHOR ="author" 
                    print(display_arabic(AUTHOR))
                if len(full_text.strip()) > 50:
                    documents.append(
                    Document(
                        page_content=full_text,
                        metadata={"source": file,"category": CATEGORY,"page": i + 1,"auteur": AUTHOR,"livre": filename_to_title(file)}
                    )
                )
            #if len(full_text.strip()) < 200:
                #raise ValueError("❌ OCR échoué ou texte insuffisant")
            print("✅ OCR terminé")
            split_text(file,documents)
        elif file.endswith(".csv"):
            #file_path = os.path.join(DATA_PATH, file)
            loader = CSVLoader(file_path)
            docs = loader.load()
            #documents.extend(docs)
            
            for doc in docs:
                doc.metadata["source"] = file
                doc.metadata["category"] = CATEGORY
                doc.metadata["auteur"] = "AUTHOR"
                doc.metadata["livre"] = filename_to_title(file)

            split_text(file,docs)
                
    #return documents

# -----------------------------
# 5)  تقسيم النص إلى Chunks
# -----------------------------
def split_text(file,documents: list[Document]) :
    processed_docs = []

    # تطبيق Stanza على كل وثيقة قبل التقطيع
    for doc in documents:
        #cleaned_text = preprocess_arabic(doc.page_content)
        paragraphs = normalize_arabic(clean_arabic(doc.page_content)).split("\n")
        cleaned_all = []

        for p in paragraphs:
            if len(p.strip()) > 2:
                cleaned_all.append(preprocess_arabic(p))

        cleaned_text = "\n".join(cleaned_all)
        processed_docs.append(Document(page_content=cleaned_text, metadata=doc.metadata))
   
        

    # تقسيم النص إلى أجزاء
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=800,
        chunk_overlap=150,
        length_function=len,
        add_start_index=True,
    )

    chunks = text_splitter.split_documents(processed_docs)
    # 🔥 هنا نضيف chunk_id
    for i, chunk in enumerate(chunks):
        chunk.metadata["chunk_id"] = i   # ✅ ID حقيقي
        #chunk.metadata["chunk_id"] = f"{chunk.metadata['source']}_{i}"
    print(display_arabic(f"✅ 1 - تم تقسيم {len(documents)} وثيقة إلى {len(chunks)} أجزاء."))
    save_to_chroma(chunks)
    print(display_arabic(file))
    print("enregistrer")
    #return chunks


# -----------------------------
# 6)  إنشاء قاعدة البيانات Chroma
# -----------------------------
def save_to_chroma(chunks: list[Document]):
    #if os.path.exists(CHROMA_PATH):
        #shutil.rmtree(CHROMA_PATH)

    embeddings = HuggingFaceEmbeddings(
    #model_name="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
    #model_name="sentence-transformers/paraphrase-multilingual-mpnet-base-v2",
    model_name="intfloat/multilingual-e5-large",
    #model_name = "aubmindlab/bert-base-arabertv2",
    #model_name = "CAMeL-Lab/bert-base-arabic-camelbert-mix",
    )
    db = Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=embeddings,
        persist_directory=CHROMA_PATH,
        
        
    )
    batch_size = 800
    
    for i in range(0, len(chunks), batch_size):
        batch = chunks[i:i + batch_size]
        db.add_documents(batch)
    #db.add_documents(chunks)
    print(display_arabic(f"✅ 2 - تم حفظ {len(chunks)} جزء في قاعدة {CHROMA_PATH}."))


# -----------------------------
# 7)  نقطة البداية
# -----------------------------
def main():
    documents =load_documents()
    #chunks = split_text(documents)
    #save_to_chroma(chunks)
    

if __name__ == "__main__":
    main()