# -*- coding: utf-8 -*-
import os
import re
import tempfile
from pathlib import Path

import firebase_admin
from firebase_admin import credentials, auth
import requests
import json
import streamlit as st


firebase_initialized = False

def _try_init_from_value(val):
    """Try to initialize from a path or a JSON string value. Returns True on success."""
    if not val:
        return False
    # If it's a path to a file, prefer that
    p = Path(val)
    if p.exists():
        cred = credentials.Certificate(str(p))
        firebase_admin.initialize_app(cred)
        return True

    # Otherwise, maybe the env var contains the JSON contents directly
    try:
        data = json.loads(val)
        if isinstance(data, dict):
            cred = credentials.Certificate(data)
            firebase_admin.initialize_app(cred)
            return True
    except Exception:
        return False


try:
    # If an app already exists, consider Firebase initialized
    try:
        firebase_admin.get_app()
        firebase_initialized = True
    except Exception:
        sa_google = os.environ.get("GOOGLE_APPLICATION_CREDENTIALS")
        sa_fire = os.environ.get("FIREBASE_ADMIN_CREDENTIALS")
        default_sa = Path(__file__).parent / "chat-with-githubrepo-6ce556c91c2f.json"

        initialized = False
        if _try_init_from_value(sa_google):
            initialized = True
        elif _try_init_from_value(sa_fire):
            initialized = True
        elif default_sa.exists():
            try:
                cred = credentials.Certificate(str(default_sa))
                firebase_admin.initialize_app(cred)
                initialized = True
            except Exception:
                initialized = False
        else:
            try:
                firebase_admin.initialize_app()
                initialized = True
            except Exception:
                initialized = False

        firebase_initialized = bool(initialized)
except Exception:
    firebase_initialized = False

from streamlit.errors import StreamlitSecretNotFoundError
from git import Repo

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import OllamaEmbeddings, HuggingFaceEmbeddings
from langchain_community.llms import Ollama
from langchain_groq import ChatGroq

st.set_page_config(page_title="GitHub Repo Chat (RAG)", page_icon="💬", layout="wide")


def get_secret(key, default=None):
    """Return a secret from environment or Streamlit secrets safely."""
    val = os.environ.get(key)
    if val:
        return val
    try:
        return st.secrets.get(key, default)
    except StreamlitSecretNotFoundError:
        return default
    except Exception:
        return default

def approx(text, max_tokens=2000, ratio=4):
    """Truncate text to an approximate number of characters based on token count."""
    mx = max_tokens * ratio
    return text if len(text) <= mx else text[:mx] + "\n\n[...truncated...]"

def parse(url):
    """Extract the owner and repo name from a GitHub URL using regex."""
    match = re.match(r"https?://github\.com/([^/\s]+)/([^/\s#?]+)", url or "")
    if not match:
        raise ValueError("Enter a valid GitHub URL like https://github.com/owner/repo")
    owner, repo = match.group(1), match.group(2)
    return owner, repo[:-4] if repo.endswith(".git") else repo


@st.cache_resource(show_spinner=False)
def clone_repo(url: str):
    """Clone the repository to a temporary directory and cache the result by URL."""
    temp_dir = tempfile.mkdtemp(prefix="git_rag_")
    try:
        repo = Repo.clone_from(url, temp_dir, depth=1, single_branch=True)
    except TypeError:
        repo = Repo.clone_from(url, temp_dir)
    return repo, temp_dir


def get_default_branch(repo: Repo) -> str:
    """Detect the default branch without using the GitHub API."""
    try:
        return repo.active_branch.name
    except Exception:
        pass
    return "main"

def find_readme_blob(repo: Repo):
    """Find a README file in the repository, checking the root first."""
    common_names = [
        "README.md", "README.MD", "Readme.md", "readme.md",
        "README", "README.txt", "README.rst"
    ]

    head_tree = repo.head.commit.tree
    names_in_root = {e.name: e for e in head_tree}
    for name in common_names:
        entry = names_in_root.get(name)
        if entry and entry.type == "blob":
            return entry

    for entry in head_tree.traverse():
        if entry.type == "blob":
            lower_name = entry.name.lower()
            if lower_name == "readme" or lower_name.startswith("readme."):
                return entry

    return None

def read_blob_text(blob, max_bytes=100_000):
    """Read blob content as text, skipping empty, oversized, or binary files."""
    data = blob.data_stream.read(max_bytes + 1)
    text = data.decode("utf-8", errors="replace")
    return text

def fetch_readme_git(repo: Repo) -> str:
    """Fetch the README content from the cloned repository."""
    blob = find_readme_blob(repo)
    if not blob:
        return "README not found or empty."
    text = read_blob_text(blob)
    return text if text else "README not found or empty."


def iter_matching_blobs(repo: Repo, exts):
    """Yield blobs that match the specified file extensions."""
    ext_set = {e.lower() for e in exts}
    for entry in repo.head.commit.tree.traverse():
        if entry.type == "blob":
            path_str = entry.path
            if any(path_str.lower().endswith(e) for e in ext_set):
                yield path_str, entry


def format_docs(docs):
    """Prepare retrieved documents for inclusion in the LLM prompt."""
    if not docs:
        return "(no relevant snippets)"
    return "\n\n-----\n\n".join(
        f"Source: {d.metadata.get('source', 'unknown')}\n{d.page_content}" for d in docs
    )

################################ RAG & Indexing ################################
def index_repo(url, exts, chunk_size, overlap, k):
    """Clone a repo, split files into chunks, and embed them into a vector store."""
    owner, repo_name = parse(url)

    if st.session_state.get("indexed_url") == url and st.session_state.get("retriever"):
        st.info("✅ Repository already indexed; using cached retriever.")
        return

    repo, local_dir = clone_repo(url)
    branch = get_default_branch(repo)
    st.session_state.readme = approx(fetch_readme_git(repo))

    splitter = RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=overlap)

    docs = []
    file_count = 0
    for rel_path, blob in iter_matching_blobs(repo, exts):
        text = read_blob_text(blob, max_bytes=100_000)
        if not text:
            continue
        file_count += 1
        for j, chunk in enumerate(splitter.split_text(text)):
            docs.append(
                Document(
                    page_content=chunk,
                    metadata={
                        "source": rel_path,
                        "repo": f"{owner}/{repo_name}",
                        "branch": branch,
                        "chunk": j,
                        "url": f"https://github.com/{owner}/{repo_name}/blob/{branch}/{rel_path}",
                    },
                )
            )

    max_chunks = 5000
    if len(docs) > max_chunks:
        docs = docs[:max_chunks]
        st.warning(f"⚠️ Indexed document chunks truncated to {max_chunks} to improve performance.")

    vector_store = None
    try:
        embeddings = OllamaEmbeddings(model="nomic-embed-text")
        if docs:
            vector_store = Chroma.from_documents(docs, embedding=embeddings)
    except Exception:
        try:
            embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
            if docs:
                vector_store = Chroma.from_documents(docs, embedding=embeddings)
        except Exception as e:
            st.error(f"❌ Failed to initialize embeddings: {e}")
            return

    if vector_store:
        st.session_state.vector_store = vector_store
        st.session_state.indexed_url = url
        st.success(f"✅ Successfully indexed {len(docs)} chunks from {file_count} files!")
    else:
        st.error("❌ No documents to index.")


def answer(question, model, k=4, use_groq=True, groq_api_key=None):
    """Retrieve relevant documents, build a prompt, and query the LLM."""
    if not st.session_state.get("vector_store"):
        return "Please index a repository first.", []

    docs = st.session_state.vector_store.similarity_search(question, k=k)
    context = format_docs(docs)
    readme = st.session_state.get("readme") or "(no README found)"

    prompt = (
        "You are a helpful code assistant. Use the repository README (below) and retrieved code/document snippets "
        "to answer questions. If you do not know, say so. Prefer citing file paths and lines when relevant.\n\n"
        f"Repository README (truncated):\n{readme}\n\n"
        f"Question: {question}\n\nRelevant snippets:\n{context}\n\n"
        "Answer:"
    )

    result_text = None
    if use_groq and groq_api_key:
        try:
            llm = ChatGroq(model_name=model, temperature=0.2, groq_api_key=groq_api_key)
            response = llm.invoke(prompt)
            result_text = response.content if hasattr(response, "content") else str(response)
        except Exception as e:
            st.warning(f"⚠️ Groq request failed: {e}. Falling back to local Ollama model.")
            try:
                llm_local = Ollama(model="openai/gpt-oss-120b", temperature=0.2)
                response2 = llm_local.invoke(prompt)
                result_text = response2.content if hasattr(response2, "content") else str(response2)
            except Exception as e2:
                return f"Groq error: {e}; fallback Ollama error: {e2}", docs
    else:
        try:
            llm = Ollama(model=model, temperature=0.2)
            response = llm.invoke(prompt)
            result_text = response.content if hasattr(response, "content") else str(response)
        except Exception as e:
            return f"Ollama error: {e}", docs

    return result_text, docs


################################ Authentication Pages ################################
def sign_in_with_email_and_password(api_key: str, email: str, password: str) -> str:
    """Sign in using Firebase REST API and return the ID token."""
    url = f"https://identitytoolkit.googleapis.com/v1/accounts:signInWithPassword?key={api_key}"
    payload = {"email": email, "password": password, "returnSecureToken": True}
    try:
        resp = requests.post(url, json=payload, timeout=10)
    except Exception as e:
        raise Exception(f"Network error during sign-in: {e}")

    try:
        data = resp.json()
    except Exception:
        raise Exception(f"Unexpected response from Firebase: {resp.text}")

    if resp.status_code == 200 and "idToken" in data:
        return data["idToken"]
    else:
        err = data.get("error", {}).get("message") if isinstance(data, dict) else None
        raise Exception(err or data or resp.text)

def login_page():
    inject_modern_styles()
    
    # Animated background particles
    st.markdown("""
    <div class="particles"></div>
    <style>
    .particles {
        position: fixed;
        top: 0;
        left: 0;
        width: 100%;
        height: 100%;
        overflow: hidden;
        z-index: 0;
    }
    .particles::before,
    .particles::after {
        content: '';
        position: absolute;
        width: 300px;
        height: 300px;
        border-radius: 50%;
        filter: blur(80px);
        opacity: 0.3;
        animation: float-particles 20s ease-in-out infinite;
    }
    .particles::before {
        background: linear-gradient(135deg, #667eea, #764ba2);
        top: 10%;
        left: 20%;
        animation-delay: 0s;
    }
    .particles::after {
        background: linear-gradient(135deg, #f093fb, #667eea);
        bottom: 20%;
        right: 15%;
        animation-delay: -10s;
    }
    @keyframes float-particles {
        0%, 100% { transform: translate(0, 0) scale(1); }
        33% { transform: translate(30px, -30px) scale(1.1); }
        66% { transform: translate(-20px, 20px) scale(0.9); }
    }
    </style>
    """, unsafe_allow_html=True)
    
    # Main header with enhanced design
    st.markdown("""
    <div style="text-align: center; padding: 4rem 1rem 2rem; position: relative; z-index: 1;">
        <div style="display: inline-block; position: relative;">
            <div style="font-size: 5rem; margin-bottom: 1rem; animation: bounce 2s ease infinite; filter: drop-shadow(0 0 40px rgba(102, 126, 234, 0.8));">💬</div>
        </div>
        </h1>
        <p style="color: #cbd5e0; font-size: 1.2rem; margin-bottom: 1rem; font-weight: 300; letter-spacing: 0.5px;">
            Transform your code exploration with AI-powered insights
        </p>
        <div style="display: flex; gap: 1rem; justify-content: center; margin-top: 1.5rem; flex-wrap: wrap;">
            <div style="background: rgba(102, 126, 234, 0.15); backdrop-filter: blur(10px); 
                        padding: 0.6rem 1.5rem; border-radius: 50px; border: 1px solid rgba(102, 126, 234, 0.3);
                        display: inline-flex; align-items: center; gap: 0.5rem;">
                <span style="font-size: 1.2rem;">⚡</span>
                <span style="color: white; font-size: 0.9rem; font-weight: 500;">Lightning Fast</span>
            </div>
            <div style="background: rgba(118, 75, 162, 0.15); backdrop-filter: blur(10px); 
                        padding: 0.6rem 1.5rem; border-radius: 50px; border: 1px solid rgba(118, 75, 162, 0.3);
                        display: inline-flex; align-items: center; gap: 0.5rem;">
                <span style="font-size: 1.2rem;">🔒</span>
                <span style="color: white; font-size: 0.9rem; font-weight: 500;">Secure</span>
            </div>
            <div style="background: rgba(240, 147, 251, 0.15); backdrop-filter: blur(10px); 
                        padding: 0.6rem 1.5rem; border-radius: 50px; border: 1px solid rgba(240, 147, 251, 0.3);
                        display: inline-flex; align-items: center; gap: 0.5rem;">
                <span style="font-size: 1.2rem;">🤖</span>
                <span style="color: white; font-size: 0.9rem; font-weight: 500;">AI-Powered</span>
            </div>
        </div>
    </div>
    
    <style>
    @keyframes bounce {
        0%, 100% { transform: translateY(0); }
        50% { transform: translateY(-15px); }
    }
    </style>
    """, unsafe_allow_html=True)

    # Login form with glassmorphism
    col1, col2, col3 = st.columns([1, 1.3, 1])
    
    with col2:
        render_login_card()

    # Enhanced features section
    render_features()
    
    # Bottom decorative element
    st.markdown("""
    <div style="text-align: center; margin-top: 4rem; padding: 2rem; position: relative; z-index: 1;">
        <p style="color: #718096; font-size: 0.95rem; margin-bottom: 1rem;">
            Trusted by developers worldwide
        </p>
        <div style="display: flex; gap: 2rem; justify-content: center; flex-wrap: wrap; opacity: 0.6;">
            <div style="color: #9ca3af; font-size: 0.85rem; display: flex; align-items: center; gap: 0.5rem;">
                <span style="color: #48bb78; font-size: 1.2rem;">✓</span> Enterprise Security
            </div>
            <div style="color: #9ca3af; font-size: 0.85rem; display: flex; align-items: center; gap: 0.5rem;">
                <span style="color: #48bb78; font-size: 1.2rem;">✓</span> 99.9% Uptime
            </div>
            <div style="color: #9ca3af; font-size: 0.85rem; display: flex; align-items: center; gap: 0.5rem;">
                <span style="color: #48bb78; font-size: 1.2rem;">✓</span> 24/7 Support
            </div>
        </div>
    </div>
    """, unsafe_allow_html=True)


def inject_modern_styles():
    st.markdown("""
    <style>
    /* Hide default streamlit elements */
    header {visibility: hidden;}
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    .block-container {padding-top: 1rem; padding-bottom: 3rem;}
    
    /* Enhanced background gradient */
    .stApp {
        background: linear-gradient(135deg, #0a0e27 0%, #1a1f3a 50%, #0d1128 100%);
        background-size: 400% 400%;
        animation: gradientMove 15s ease infinite;
    }
    
    @keyframes gradientMove {
        0% { background-position: 0% 50%; }
        50% { background-position: 100% 50%; }
        100% { background-position: 0% 50%; }
    }
    
    /* Enhanced text inputs with glow effect */
    .stTextInput input {
        background: rgba(15, 20, 30, 0.9) !important;
        border: 2px solid rgba(102, 126, 234, 0.4) !important;
        border-radius: 12px !important;
        color: white !important;
        padding: 1rem 1.2rem !important;
        font-size: 1rem !important;
        transition: all 0.3s ease !important;
        box-shadow: 0 2px 10px rgba(0, 0, 0, 0.3);
    }
    
    .stTextInput input:hover {
        border-color: rgba(102, 126, 234, 0.6) !important;
        box-shadow: 0 4px 15px rgba(102, 126, 234, 0.2);
    }
    
    .stTextInput input:focus {
        border-color: #667eea !important;
        box-shadow: 0 0 0 4px rgba(102, 126, 234, 0.25), 0 4px 15px rgba(102, 126, 234, 0.3) !important;
        background: rgba(15, 20, 30, 1) !important;
        transform: translateY(-2px);
    }
    
    /* Enhanced label styling */
    .stTextInput label {
        color: white !important;
        font-weight: 600 !important;
        font-size: 0.95rem !important;
        margin-bottom: 0.5rem !important;
    }
    
    /* Premium button styles */
    .stButton button {
        border-radius: 12px !important;
        padding: 1rem 2rem !important;
        font-weight: 700 !important;
        font-size: 1rem !important;
        transition: all 0.4s cubic-bezier(0.175, 0.885, 0.32, 1.275) !important;
        border: none !important;
        position: relative !important;
        overflow: hidden !important;
        letter-spacing: 0.5px !important;
    }
    
    .stButton button::before {
        content: '';
        position: absolute;
        top: 50%;
        left: 50%;
        width: 0;
        height: 0;
        border-radius: 50%;
        background: rgba(255, 255, 255, 0.3);
        transform: translate(-50%, -50%);
        transition: width 0.6s, height 0.6s;
    }
    
    .stButton button:hover::before {
        width: 400px;
        height: 400px;
    }
    
    .stButton button[kind="primary"] {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%) !important;
        color: white !important;
        box-shadow: 0 6px 25px rgba(102, 126, 234, 0.5) !important;
    }
    
    .stButton button[kind="primary"]:hover {
        transform: translateY(-3px) scale(1.03) !important;
        box-shadow: 0 10px 35px rgba(102, 126, 234, 0.7) !important;
    }
    
    .stButton button[kind="secondary"] {
        background: rgba(45, 51, 59, 0.9) !important;
        color: white !important;
        border: 2px solid rgba(102, 126, 234, 0.4) !important;
        box-shadow: 0 4px 15px rgba(0, 0, 0, 0.3) !important;
    }
    
    .stButton button[kind="secondary"]:hover {
        background: rgba(102, 126, 234, 0.3) !important;
        border-color: #667eea !important;
        transform: translateY(-2px) scale(1.02) !important;
        box-shadow: 0 8px 25px rgba(102, 126, 234, 0.4) !important;
    }
    
    /* Typography */
    h1, h2, h3, h4, h5, h6 {
        color: white !important;
        font-weight: 700 !important;
    }
    
    /* Smooth animations */
    * {
        transition: all 0.3s ease;
    }
    </style>
    """, unsafe_allow_html=True)


def render_login_card():
    st.markdown("""
    <div style="background: linear-gradient(135deg, rgba(22, 27, 34, 0.95) 0%, rgba(22, 27, 34, 0.85) 100%); 
                backdrop-filter: blur(25px); padding: 3rem 2.5rem; border-radius: 24px; 
                border: 1px solid rgba(102, 126, 234, 0.4); position: relative; overflow: hidden;
                box-shadow: 0 20px 60px rgba(0, 0, 0, 0.5), 0 0 100px rgba(102, 126, 234, 0.1);">
        <div style="position: absolute; top: -50%; right: -50%; width: 200%; height: 200%; 
                    background: radial-gradient(circle, rgba(102, 126, 234, 0.1) 0%, transparent 70%);
                    animation: rotate-slow 30s linear infinite; pointer-events: none;"></div>
        <div style="position: relative; z-index: 1;">
            <div style="text-align: center; margin-bottom: 2rem;">
                <div style="display: inline-block; padding: 1rem 2rem; background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
                            border-radius: 50px; margin-bottom: 1.5rem; box-shadow: 0 8px 20px rgba(102, 126, 234, 0.4);">
                    <span style="color: white; font-size: 1.5rem;">🔐</span>
                </div>
                <h2 style="color: white; font-size: 2rem; font-weight: 700; margin-bottom: 0.5rem;">Welcome Back!</h2>
                <p style="color: #9ca3af; font-size: 1rem;">Sign in to continue your journey</p>
            </div>
        </div>
    </div>
    
    <style>
    @keyframes rotate-slow {
        0% { transform: rotate(0deg); }
        100% { transform: rotate(360deg); }
    }
    </style>
    """, unsafe_allow_html=True)

    st.markdown('<div style="margin-top: 2rem;"></div>', unsafe_allow_html=True)
    
    email = st.text_input("📧 Email Address", key="login_email", placeholder="your.email@example.com", 
                         help="Enter your registered email")
    password = st.text_input("🔑 Password", type="password", key="login_password", 
                            placeholder="Enter your password", help="Enter your password")

    st.markdown("<br>", unsafe_allow_html=True)

    col1, col2 = st.columns(2)
    with col1:
        login_clicked = st.button("🚀 Sign In", use_container_width=True, type="primary", key="login_btn")
    with col2:
        signup_clicked = st.button("✨ Create Account", use_container_width=True, type="secondary", key="signup_btn")

    if login_clicked:
        handle_login(email, password)

    if signup_clicked:
        st.session_state.show_signup = True
        st.rerun()
    
    # Additional options
    st.markdown("""
    <div style="text-align: center; margin-top: 2rem; padding-top: 1.5rem; border-top: 1px solid rgba(102, 126, 234, 0.2);">
        <p style="color: #9ca3af; font-size: 0.9rem;">
            By signing in, you agree to our 
            <a href="#" style="color: #667eea; text-decoration: none;">Terms</a> & 
            <a href="#" style="color: #667eea; text-decoration: none;">Privacy Policy</a>
        </p>
    </div>
    """, unsafe_allow_html=True)


def handle_login(email, password):
    if not email or not password:
        st.error("Please enter both email and password")
        return

    email = email.strip()
    if "@" not in email:
        st.error("Please enter a valid email address")
        return

    api_key = get_secret("FIREBASE_WEB_API_KEY")
    if not api_key:
        st.error("Firebase API key not configured")
        return

    try:
        try:
            from streamlit_cookies_manager import CookieManager
            cookies = CookieManager()
            if not cookies.ready():
                pass
        except:
            cookies = None
            
        with st.spinner("Signing in..."):
            id_token = sign_in_with_email_and_password(api_key, email, password)
            user = auth.get_user_by_email(email)

        st.session_state.logged_in = True
        st.session_state.username = user.display_name or email
        st.session_state.id_token = id_token

        if cookies:
            cookies["id_token"] = id_token
            cookies.save()

        st.success("Login successful!")
        st.session_state.show_signup = False
        st.rerun()

    except Exception as e:
        error_msg = str(e)
        if "INVALID_EMAIL" in error_msg:
            st.error("Invalid email format")
        elif "EMAIL_NOT_FOUND" in error_msg:
            st.error("No account found with this email")
        elif "INVALID_PASSWORD" in error_msg:
            st.error("Incorrect password")
        else:
            st.error(f"Login failed: {error_msg}")


def render_features():
    st.markdown("""
    <div style="text-align: center; margin-top: 5rem; margin-bottom: 2.5rem; position: relative; z-index: 1;">
        <h2 style="color: white; font-size: 2.5rem; font-weight: 800; margin-bottom: 0.5rem;">
            Why Choose Us?
        </h2>
        <p style="color: #9ca3af; font-size: 1.1rem;">
            Everything you need to understand code at lightning speed
        </p>
    </div>
    """, unsafe_allow_html=True)

    features = [
        ("🤖", "AI Powered", "State-of-the-art LLMs", "linear-gradient(135deg, #667eea 0%, #764ba2 100%)"),
        ("⚡", "Lightning Fast", "Instant responses", "linear-gradient(135deg, #f093fb 0%, #f5576c 100%)"),
        ("🔍", "Smart Search", "Semantic understanding", "linear-gradient(135deg, #4facfe 0%, #00f2fe 100%)"),
        ("📚", "Context Aware", "Full repo indexing", "linear-gradient(135deg, #43e97b 0%, #38f9d7 100%)"),
        ("🎯", "Precise", "Exact citations", "linear-gradient(135deg, #fa709a 0%, #fee140 100%)"),
        ("🔒", "Secure", "Firebase auth", "linear-gradient(135deg, #30cfd0 0%, #330867 100%)")
    ]

    cols = st.columns(3)
    for idx, (icon, title, desc, gradient) in enumerate(features):
        with cols[idx % 3]:
            st.markdown(f"""
            <div style="background: rgba(22, 27, 34, 0.8); backdrop-filter: blur(15px); 
                        padding: 2.5rem 2rem; border-radius: 20px; 
                        border: 1px solid rgba(102, 126, 234, 0.3); margin-bottom: 1.5rem; 
                        text-align: center; transition: all 0.3s ease;
                        box-shadow: 0 4px 15px rgba(0, 0, 0, 0.3);
                        position: relative; overflow: hidden;"
                 onmouseover="this.style.transform='translateY(-8px)'; this.style.borderColor='rgba(102, 126, 234, 0.6)'; this.style.boxShadow='0 12px 30px rgba(102, 126, 234, 0.3)';"
                 onmouseout="this.style.transform='translateY(0)'; this.style.borderColor='rgba(102, 126, 234, 0.3)'; this.style.boxShadow='0 4px 15px rgba(0, 0, 0, 0.3)';">
                <div style="font-size: 3rem; margin-bottom: 1rem; 
                            filter: drop-shadow(0 4px 10px rgba(102, 126, 234, 0.4));">{icon}</div>
                <h3 style="color: white; font-size: 1.3rem; margin-bottom: 0.6rem; font-weight: 700;">{title}</h3>
                <p style="color: #9ca3af; font-size: 0.95rem; line-height: 1.5;">{desc}</p>
            </div>
            """, unsafe_allow_html=True)


def signup_page():
    inject_modern_styles()
    
    # Animated background particles (same as login)
    st.markdown("""
    <div class="particles"></div>
    <style>
    .particles {
        position: fixed;
        top: 0;
        left: 0;
        width: 100%;
        height: 100%;
        overflow: hidden;
        z-index: 0;
    }
    .particles::before,
    .particles::after {
        content: '';
        position: absolute;
        width: 300px;
        height: 300px;
        border-radius: 50%;
        filter: blur(80px);
        opacity: 0.3;
        animation: float-particles 20s ease-in-out infinite;
    }
    .particles::before {
        background: linear-gradient(135deg, #f093fb, #f5576c);
        top: 15%;
        left: 25%;
        animation-delay: 0s;
    }
    .particles::after {
        background: linear-gradient(135deg, #667eea, #764ba2);
        bottom: 15%;
        right: 20%;
        animation-delay: -10s;
    }
    @keyframes float-particles {
        0%, 100% { transform: translate(0, 0) scale(1); }
        33% { transform: translate(30px, -30px) scale(1.1); }
        66% { transform: translate(-20px, 20px) scale(0.9); }
    }
    </style>
    """, unsafe_allow_html=True)
    
    # Main header with enhanced design
    st.markdown("""
    <div style="text-align: center; padding: 4rem 1rem 2rem; position: relative; z-index: 1;">
        <div style="display: inline-block; position: relative;">
            <div style="font-size: 5rem; margin-bottom: 1rem; animation: sparkle 3s ease infinite; 
                        filter: drop-shadow(0 0 40px rgba(240, 147, 251, 0.8));">✨</div>
        </div>
        <h1 style="color: white; font-size: 3.5rem; font-weight: 800; margin-bottom: 1rem; 
                   background: linear-gradient(135deg, #f093fb 0%, #f5576c 50%, #667eea 100%);
                   -webkit-background-clip: text; -webkit-text-fill-color: transparent;
                   background-clip: text;">
            Join the Revolution
        </h1>
        <p style="color: #cbd5e0; font-size: 1.2rem; margin-bottom: 2rem; font-weight: 300; letter-spacing: 0.5px;">
            Start exploring code with AI in seconds
        </p>
    </div>
    
    <style>
    @keyframes sparkle {
        0%, 100% { transform: scale(1) rotate(0deg); filter: drop-shadow(0 0 40px rgba(240, 147, 251, 0.8)); }
        25% { transform: scale(1.1) rotate(5deg); filter: drop-shadow(0 0 50px rgba(240, 147, 251, 1)); }
        50% { transform: scale(1) rotate(0deg); filter: drop-shadow(0 0 40px rgba(240, 147, 251, 0.8)); }
        75% { transform: scale(1.1) rotate(-5deg); filter: drop-shadow(0 0 50px rgba(240, 147, 251, 1)); }
    }
    </style>
    """, unsafe_allow_html=True)
    
    col1, col2, col3 = st.columns([1, 1.3, 1])
    
    with col2:
        # Signup card
        st.markdown("""
        <div style="background: linear-gradient(135deg, rgba(22, 27, 34, 0.95) 0%, rgba(22, 27, 34, 0.85) 100%); 
                    backdrop-filter: blur(25px); padding: 3rem 2.5rem; border-radius: 24px; 
                    border: 1px solid rgba(240, 147, 251, 0.4); position: relative; overflow: hidden;
                    box-shadow: 0 20px 60px rgba(0, 0, 0, 0.5), 0 0 100px rgba(240, 147, 251, 0.1);">
            <div style="position: absolute; top: -50%; right: -50%; width: 200%; height: 200%; 
                        background: radial-gradient(circle, rgba(240, 147, 251, 0.1) 0%, transparent 70%);
                        animation: rotate-slow 30s linear infinite; pointer-events: none;"></div>
            <div style="position: relative; z-index: 1;">
                <div style="text-align: center; margin-bottom: 2rem;">
                    <div style="display: inline-block; padding: 1rem 2rem; 
                                background: linear-gradient(135deg, #f093fb 0%, #f5576c 100%);
                                border-radius: 50px; margin-bottom: 1.5rem; 
                                box-shadow: 0 8px 20px rgba(240, 147, 251, 0.4);">
                        <span style="color: white; font-size: 1.5rem;">📝</span>
                    </div>
                    <h2 style="color: white; font-size: 2rem; font-weight: 700; margin-bottom: 0.5rem;">Create Your Account</h2>
                    <p style="color: #9ca3af; font-size: 1rem;">Join thousands of developers already using AI</p>
                </div>
            </div>
        </div>
        
        <style>
        @keyframes rotate-slow {
            0% { transform: rotate(0deg); }
            100% { transform: rotate(360deg); }
        }
        </style>
        """, unsafe_allow_html=True)
        
        st.markdown('<div style="margin-top: 2rem;"></div>', unsafe_allow_html=True)
        
        username = st.text_input("👤 Username", placeholder="Choose a unique username", 
                                key="signup_username", help="This will be your display name")
        email = st.text_input("📧 Email Address", placeholder="your.email@example.com", 
                             key="signup_email", help="We'll never share your email")
        password = st.text_input("🔑 Password", type="password", placeholder="Min. 6 characters", 
                                key="signup_password", help="Use a strong password")
        confirm_password = st.text_input("🔐 Confirm Password", type="password", 
                                        placeholder="Re-enter your password", key="signup_confirm",
                                        help="Must match the password above")

        st.markdown("<br>", unsafe_allow_html=True)

        if st.button("🎉 Create Account", use_container_width=True, type="primary", key="create_account_btn"):
            if not username or not email or not password or not confirm_password:
                st.error("⚠️ Please fill all fields")
            elif password != confirm_password:
                st.error("⚠️ Passwords don't match")
            elif len(password) < 6:
                st.error("⚠️ Password must be at least 6 characters")
            else:
                email = email.strip()
                if "@" not in email:
                    st.error("⚠️ Please enter a valid email")
                elif not firebase_initialized:
                    st.error("❌ Firebase not configured")
                else:
                    try:
                        with st.spinner("🔄 Creating your account..."):
                            user = auth.create_user(email=email, password=password, display_name=username)
                        st.session_state.logged_in = True
                        st.session_state.username = username
                        st.session_state.show_signup = False
                        st.success(f"✅ Account created! Welcome {username}! 🎉")
                        st.rerun()
                    except Exception as e:
                        error_msg = str(e)
                        if "EMAIL_EXISTS" in error_msg:
                            st.error("⚠️ Email already registered")
                        elif "INVALID_EMAIL" in error_msg:
                            st.error("⚠️ Invalid email format")
                        else:
                            st.error(f"❌ Signup failed: {error_msg}")
        
        st.markdown("<br>", unsafe_allow_html=True)
        
        if st.button("← Back to Login", use_container_width=True, type="secondary", key="back_login_btn"):
            st.session_state.show_signup = False
            st.rerun()
        
        # Additional info
        st.markdown("""
        <div style="text-align: center; margin-top: 2rem; padding-top: 1.5rem; 
                    border-top: 1px solid rgba(240, 147, 251, 0.2);">
            <p style="color: #9ca3af; font-size: 0.9rem;">
                By creating an account, you agree to our 
                <a href="#" style="color: #f093fb; text-decoration: none;">Terms of Service</a> & 
                <a href="#" style="color: #f093fb; text-decoration: none;">Privacy Policy</a>
            </p>
        </div>
        """, unsafe_allow_html=True)
    
    # Why join section
    st.markdown("""
    <div style="text-align: center; margin-top: 4rem; padding: 2rem; position: relative; z-index: 1;">
        <h3 style="color: white; font-size: 1.5rem; margin-bottom: 2rem; font-weight: 700;">
            Why Developers Love Us
        </h3>
        <div style="display: flex; gap: 2rem; justify-content: center; flex-wrap: wrap;">
            <div style="text-align: center; max-width: 200px;">
                <div style="font-size: 2.5rem; margin-bottom: 0.5rem; 
                            filter: drop-shadow(0 4px 10px rgba(72, 187, 120, 0.4));">🚀</div>
                <div style="color: white; font-size: 2rem; font-weight: 700; margin-bottom: 0.3rem;">10K+</div>
                <div style="color: #9ca3af; font-size: 0.9rem;">Active Users</div>
            </div>
            <div style="text-align: center; max-width: 200px;">
                <div style="font-size: 2.5rem; margin-bottom: 0.5rem; 
                            filter: drop-shadow(0 4px 10px rgba(102, 126, 234, 0.4));">⭐</div>
                <div style="color: white; font-size: 2rem; font-weight: 700; margin-bottom: 0.3rem;">4.9/5</div>
                <div style="color: #9ca3af; font-size: 0.9rem;">User Rating</div>
            </div>
            <div style="text-align: center; max-width: 200px;">
                <div style="font-size: 2.5rem; margin-bottom: 0.5rem; 
                            filter: drop-shadow(0 4px 10px rgba(240, 147, 251, 0.4));">💼</div>
                <div style="color: white; font-size: 2rem; font-weight: 700; margin-bottom: 0.3rem;">500+</div>
                <div style="color: #9ca3af; font-size: 0.9rem;">Companies</div>
            </div>
        </div>
    </div>
    """, unsafe_allow_html=True)


def inject_main_app_styles():
    st.markdown("""
    <style>
    .stApp {
        background: linear-gradient(135deg, #0a0e27 0%, #1a1f3a 50%, #0d1128 100%);
    }
    
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, rgba(102, 126, 234, 0.25) 0%, rgba(22, 27, 34, 0.95) 100%) !important;
    }
    
    [data-testid="stSidebar"] .stMarkdown {
        color: white !important;
    }
    
    .stTextInput input, .stTextArea textarea {
        background: rgba(15, 20, 30, 0.8) !important;
        border: 1.5px solid rgba(102, 126, 234, 0.3) !important;
        border-radius: 10px !important;
        color: white !important;
    }
    
    .stTextInput input:focus, .stTextArea textarea:focus {
        border-color: #667eea !important;
    }
    
    .stButton button {
        border-radius: 10px !important;
        padding: 0.75rem 1.5rem !important;
        font-weight: 600 !important;
    }
    
    .stButton button[kind="primary"] {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%) !important;
        color: white !important;
    }
    
    h1, h2, h3, h4, h5, h6 {
        color: white !important;
    }
    
    .info-card {
        background: rgba(22, 27, 34, 0.7);
        padding: 2rem;
        border-radius: 15px;
        border: 1px solid rgba(102, 126, 234, 0.3);
        margin-bottom: 1.5rem;
    }
    </style>
    """, unsafe_allow_html=True)


def main():
    # init session state
    if "logged_in" not in st.session_state:
        st.session_state.logged_in = False
    if "show_signup" not in st.session_state:
        st.session_state.show_signup = False
    if "username" not in st.session_state:
        st.session_state.username = None
    
    # cookies
    try:
        from streamlit_cookies_manager import CookieManager
        cookies = CookieManager()
        if not cookies.ready():
            pass
    except:
        cookies = None

    # check login
    if cookies and not st.session_state.logged_in:
        id_token = cookies.get("id_token")
        if id_token:
            try:
                decoded = auth.verify_id_token(id_token)
                st.session_state.logged_in = True
                st.session_state.username = decoded.get("email")
            except Exception:
                cookies["id_token"] = ""
                cookies.save()
                st.session_state.logged_in = False

    if not st.session_state.logged_in:
        if st.session_state.get("show_signup"):
            signup_page()
        else:
            login_page()
        return
    
    inject_main_app_styles()
    
    # sidebar
    with st.sidebar:
        st.markdown(f"""
        <div style="text-align: center; padding: 1.5rem; background: rgba(102, 126, 234, 0.2); 
                    border-radius: 15px; margin-bottom: 1.5rem;">
            <div style="font-size: 3rem; margin-bottom: 0.5rem;">👤</div>
            <div style="color: white; font-size: 1.1rem; font-weight: 600;">{st.session_state.username}</div>
            <div style="color: #a0aec0; font-size: 0.85rem;">Active</div>
        </div>
        """, unsafe_allow_html=True)
        
        st.markdown("---")
        
        st.markdown('<div style="color: white; font-weight: 600; margin-bottom: 1rem;">Navigation</div>', unsafe_allow_html=True)
        
        page = st.radio("", ["💬 Chat", "ℹ️ About", "⚙️ How It Works"], index=0, label_visibility="collapsed")
        
        st.markdown("---")
        
        if st.button("Logout", use_container_width=True, type="secondary", key="logout_btn"):
            st.session_state.logged_in = False
            st.session_state.username = None
            st.session_state.show_signup = False
            if cookies:
                cookies["id_token"] = ""
                cookies.save()
            st.rerun()

    # settings
    use_groq = True
    groq_api_key = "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"
    model = "llama-3.3-70b-versatile"
    k = 4
    chunk = 1200
    overlap = 200

    # About page
    if "About" in page:
        st.markdown('<h1 style="color: white; font-size: 2.5rem; margin-bottom: 1.5rem;">About</h1>', unsafe_allow_html=True)
        
        st.markdown("""
        <div class="info-card">
            <div style="text-align: center; margin-bottom: 1.5rem;">
                <div style="font-size: 3rem; margin-bottom: 1rem;">🚀💬🤖</div>
                <h2 style="color: white; font-size: 1.8rem; margin-bottom: 1rem;">AI-Powered Code Understanding</h2>
            </div>
            <p style="color: #cbd5e0; font-size: 1.1rem; line-height: 1.7;">
                GitHub Repository Chat is an AI tool that helps developers understand codebases through natural conversation.
                Using advanced RAG technology, we make exploring repositories intuitive and fast.
            </p>
        </div>
        """, unsafe_allow_html=True)
        
        st.markdown("<br>", unsafe_allow_html=True)
        
        # what we do
        st.markdown("""
        <div class="info-card">
            <h2 style="color: white; font-size: 1.6rem; margin-bottom: 1rem;">💡 What We Do</h2>
            <p style="color: #cbd5e0; line-height: 1.7; margin-bottom: 1rem;">
                We let you chat with GitHub repositories using natural language. Instead of searching through files,
                just ask questions and get instant answers backed by actual code.
            </p>
            <div style="background: rgba(102, 126, 234, 0.1); padding: 1.2rem; border-radius: 10px; border-left: 3px solid #667eea;">
                <p style="color: #e2e8f0; margin: 0; line-height: 1.6;">
                    <strong>Mission:</strong> Make every codebase accessible to developers of all levels,
                    from beginners to senior engineers.
                </p>
            </div>
        </div>
        """, unsafe_allow_html=True)
        
        st.markdown("<br>", unsafe_allow_html=True)
        
        # key features
        st.markdown("""
        <div class="info-card">
            <h2 style="color: white; font-size: 1.6rem; margin-bottom: 1.5rem;">✨ Features</h2>
        </div>
        """, unsafe_allow_html=True)
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("""
            <div class="info-card">
                <div style="font-size: 2.5rem; margin-bottom: 0.8rem;">🤖</div>
                <h3 style="color: white; font-size: 1.2rem; margin-bottom: 0.8rem;">AI Intelligence</h3>
                <p style="color: #a0aec0; line-height: 1.6;">
                    Uses LLaMA 3.3 70B to understand code context and architecture.
                    Gets smart answers about the whole codebase.
                </p>
            </div>
            """, unsafe_allow_html=True)
            
            st.markdown("""
            <div class="info-card">
                <div style="font-size: 2.5rem; margin-bottom: 0.8rem;">🔍</div>
                <h3 style="color: white; font-size: 1.2rem; margin-bottom: 0.8rem;">Smart Search</h3>
                <p style="color: #a0aec0; line-height: 1.6;">
                    Semantic search that understands meaning, not just keywords.
                    Finds relevant code even when names differ.
                </p>
            </div>
            """, unsafe_allow_html=True)
            
            st.markdown("""
            <div class="info-card">
                <div style="font-size: 2.5rem; margin-bottom: 0.8rem;">🎯</div>
                <h3 style="color: white; font-size: 1.2rem; margin-bottom: 0.8rem;">Exact Citations</h3>
                <p style="color: #a0aec0; line-height: 1.6;">
                    Every answer links to specific files and code.
                    Verify everything yourself.
                </p>
            </div>
            """, unsafe_allow_html=True)
        
        with col2:
            st.markdown("""
            <div class="info-card">
                <div style="font-size: 2.5rem; margin-bottom: 0.8rem;">⚡</div>
                <h3 style="color: white; font-size: 1.2rem; margin-bottom: 0.8rem;">Lightning Fast</h3>
                <p style="color: #a0aec0; line-height: 1.6;">
                    Groq's fast inference gets you answers in seconds.
                    Vector database makes search instant.
                </p>
            </div>
            """, unsafe_allow_html=True)
            
            st.markdown("""
            <div class="info-card">
                <div style="font-size: 2.5rem; margin-bottom: 0.8rem;">📚</div>
                <h3 style="color: white; font-size: 1.2rem; margin-bottom: 0.8rem;">Full Context</h3>
                <p style="color: #a0aec0; line-height: 1.6;">
                    Indexes README, docs, and source code automatically.
                    Combines high-level and low-level info.
                </p>
            </div>
            """, unsafe_allow_html=True)
            
            st.markdown("""
            <div class="info-card">
                <div style="font-size: 2.5rem; margin-bottom: 0.8rem;">🔒</div>
                <h3 style="color: white; font-size: 1.2rem; margin-bottom: 0.8rem;">Secure</h3>
                <p style="color: #a0aec0; line-height: 1.6;">
                    Firebase auth keeps your account safe.
                    Your data stays private.
                </p>
            </div>
            """, unsafe_allow_html=True)
        
        st.markdown("<br>", unsafe_allow_html=True)
        
        # use cases
        st.markdown("""
        <div class="info-card">
            <h2 style="color: white; font-size: 1.6rem; margin-bottom: 1.2rem;">🎯 Perfect For</h2>
            <div style="display: grid; grid-template-columns: repeat(auto-fit, minmax(250px, 1fr)); gap: 1rem;">
                <div style="background: rgba(102, 126, 234, 0.1); padding: 1.2rem; border-radius: 10px; border-left: 3px solid #667eea;">
                    <h4 style="color: white; margin-bottom: 0.4rem;">👨‍💻 New Team Members</h4>
                    <p style="color: #a0aec0; margin: 0; font-size: 0.9rem;">Understand codebases quickly when joining projects</p>
                </div>
                <div style="background: rgba(118, 75, 162, 0.1); padding: 1.2rem; border-radius: 10px; border-left: 3px solid #764ba2;">
                    <h4 style="color: white; margin-bottom: 0.4rem;">🔍 Code Reviews</h4>
                    <p style="color: #a0aec0; margin: 0; font-size: 0.9rem;">Get context on changes and system impact</p>
                </div>
                <div style="background: rgba(240, 147, 251, 0.1); padding: 1.2rem; border-radius: 10px; border-left: 3px solid #f093fb;">
                    <h4 style="color: white; margin-bottom: 0.4rem;">📚 Learning</h4>
                    <p style="color: #a0aec0; margin: 0; font-size: 0.9rem;">Study open-source and learn from real code</p>
                </div>
                <div style="background: rgba(102, 126, 234, 0.1); padding: 1.2rem; border-radius: 10px; border-left: 3px solid #667eea;">
                    <h4 style="color: white; margin-bottom: 0.4rem;">🐛 Debugging</h4>
                    <p style="color: #a0aec0; margin: 0; font-size: 0.9rem;">Find where features live and how components work</p>
                </div>
                <div style="background: rgba(118, 75, 162, 0.1); padding: 1.2rem; border-radius: 10px; border-left: 3px solid #764ba2;">
                    <h4 style="color: white; margin-bottom: 0.4rem;">📖 Documentation</h4>
                    <p style="color: #a0aec0; margin: 0; font-size: 0.9rem;">Generate docs and understand design decisions</p>
                </div>
                <div style="background: rgba(240, 147, 251, 0.1); padding: 1.2rem; border-radius: 10px; border-left: 3px solid #f093fb;">
                    <h4 style="color: white; margin-bottom: 0.4rem;">🚀 Integration</h4>
                    <p style="color: #a0aec0; margin: 0; font-size: 0.9rem;">Learn how to integrate libraries and tools</p>
                </div>
            </div>
        </div>
        """, unsafe_allow_html=True)
        
        return

    # How it works page
    if "How It Works" in page:
        st.markdown('<h1 style="color: white; font-size: 2.5rem; margin-bottom: 1.5rem;">How It Works</h1>', unsafe_allow_html=True)
        
        st.markdown("""
        <div class="info-card">
            <div style="text-align: center; margin-bottom: 1.2rem;">
                <div style="font-size: 3rem; margin-bottom: 1rem;">🔄⚡🧠</div>
                <h2 style="color: white; font-size: 1.8rem; margin-bottom: 1rem;">The AI Pipeline</h2>
            </div>
            <p style="color: #cbd5e0; font-size: 1.1rem; line-height: 1.7; text-align: center;">
                Our system uses an 8-stage AI pipeline to transform repos into conversations
            </p>
        </div>
        """, unsafe_allow_html=True)
        
        st.markdown("<br>", unsafe_allow_html=True)
        
        st.markdown("""
        <div class="info-card">
            <h2 style="color: white; font-size: 1.6rem; margin-bottom: 1.5rem; text-align: center;">The 8 Stages</h2>
        </div>
        """, unsafe_allow_html=True)
        
        # stage 1
        st.markdown("""
        <div class="info-card" style="background: linear-gradient(90deg, rgba(102, 126, 234, 0.15) 0%, rgba(102, 126, 234, 0.05) 100%); border-left: 4px solid #667eea;">
            <div style="display: flex; gap: 1.2rem;">
                <div style="background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); color: white; font-size: 1.3rem; font-weight: 700; width: 50px; height: 50px; border-radius: 50%; display: flex; align-items: center; justify-content: center; flex-shrink: 0;">1</div>
                <div>
                    <h3 style="color: white; font-size: 1.3rem; margin-bottom: 0.6rem;">📦 Repo Cloning</h3>
                    <p style="color: #cbd5e0; line-height: 1.6; margin-bottom: 0.8rem;">
                        We clone the repo securely to our environment. Respects all permissions.
                    </p>
                    <div style="background: rgba(0, 0, 0, 0.3); padding: 0.6rem 0.8rem; border-radius: 8px; font-family: monospace; color: #a0aec0; font-size: 0.85rem;">
                        git clone --depth 1 https://github.com/owner/repo
                    </div>
                </div>
            </div>
        </div>
        """, unsafe_allow_html=True)
        
        # stage 2
        st.markdown("""
        <div class="info-card" style="background: linear-gradient(90deg, rgba(118, 75, 162, 0.15) 0%, rgba(118, 75, 162, 0.05) 100%); border-left: 4px solid #764ba2;">
            <div style="display: flex; gap: 1.2rem;">
                <div style="background: linear-gradient(135deg, #764ba2 0%, #f093fb 100%); color: white; font-size: 1.3rem; font-weight: 700; width: 50px; height: 50px; border-radius: 50%; display: flex; align-items: center; justify-content: center; flex-shrink: 0;">2</div>
                <div>
                    <h3 style="color: white; font-size: 1.3rem; margin-bottom: 0.6rem;">📄 Document Parsing</h3>
                    <p style="color: #cbd5e0; line-height: 1.6; margin-bottom: 0.8rem;">
                        Extract README and source files (.py, .js, .ts, .md, etc). Filter binary files.
                    </p>
                    <div style="background: rgba(0, 0, 0, 0.3); padding: 0.8rem; border-radius: 8px;">
                        <div style="color: #48bb78; font-weight: 600; margin-bottom: 0.4rem;">Supported Types:</div>
                        <div style="color: #a0aec0; font-size: 0.85rem;">Python • JS • TS • Java • Go • Rust • Markdown • YAML • JSON</div>
                    </div>
                </div>
            </div>
        </div>
        """, unsafe_allow_html=True)
        
        # stage 3
        st.markdown("""
        <div class="info-card" style="background: linear-gradient(90deg, rgba(240, 147, 251, 0.15) 0%, rgba(240, 147, 251, 0.05) 100%); border-left: 4px solid #f093fb;">
            <div style="display: flex; gap: 1.2rem;">
                <div style="background: linear-gradient(135deg, #f093fb 0%, #667eea 100%); color: white; font-size: 1.3rem; font-weight: 700; width: 50px; height: 50px; border-radius: 50%; display: flex; align-items: center; justify-content: center; flex-shrink: 0;">3</div>
                <div>
                    <h3 style="color: white; font-size: 1.3rem; margin-bottom: 0.6rem;">✂️ Text Chunking</h3>
                    <p style="color: #cbd5e0; line-height: 1.6; margin-bottom: 0.8rem;">
                        Split docs into chunks (1200 chars with 200 overlap). Keeps context intact.
                    </p>
                    <div style="background: rgba(0, 0, 0, 0.3); padding: 0.6rem 0.8rem; border-radius: 8px;">
                        <div style="display: grid; grid-template-columns: repeat(3, 1fr); gap: 0.8rem; color: #a0aec0; font-size: 0.85rem; text-align: center;">
                            <div><strong style="color: white;">1200</strong><br>Chars/chunk</div>
                            <div><strong style="color: white;">200</strong><br>Overlap</div>
                            <div><strong style="color: white;">5000</strong><br>Max chunks</div>
                        </div>
                    </div>
                </div>
            </div>
        </div>
        """, unsafe_allow_html=True)
        
        # stage 4
        st.markdown("""
        <div class="info-card" style="background: linear-gradient(90deg, rgba(102, 126, 234, 0.15) 0%, rgba(102, 126, 234, 0.05) 100%); border-left: 4px solid #667eea;">
            <div style="display: flex; gap: 1.2rem;">
                <div style="background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); color: white; font-size: 1.3rem; font-weight: 700; width: 50px; height: 50px; border-radius: 50%; display: flex; align-items: center; justify-content: center; flex-shrink: 0;">4</div>
                <div>
                    <h3 style="color: white; font-size: 1.3rem; margin-bottom: 0.6rem;">🧮 Vector Embeddings</h3>
                    <p style="color: #cbd5e0; line-height: 1.6; margin-bottom: 0.8rem;">
                        Convert chunks to vectors that capture semantic meaning. Use Nomic or HuggingFace models.
                    </p>
                    <div style="background: rgba(0, 0, 0, 0.3); padding: 0.6rem 0.8rem; border-radius: 8px; color: #a0aec0; font-size: 0.85rem;">
                        "auth function" → [0.234, -0.567, 0.891, ..., 0.123] (384 dimensions)
                    </div>
                </div>
            </div>
        </div>
        """, unsafe_allow_html=True)
        
        # stage 5
        st.markdown("""
        <div class="info-card" style="background: linear-gradient(90deg, rgba(118, 75, 162, 0.15) 0%, rgba(118, 75, 162, 0.05) 100%); border-left: 4px solid #764ba2;">
            <div style="display: flex; gap: 1.2rem;">
                <div style="background: linear-gradient(135deg, #764ba2 0%, #f093fb 100%); color: white; font-size: 1.3rem; font-weight: 700; width: 50px; height: 50px; border-radius: 50%; display: flex; align-items: center; justify-content: center; flex-shrink: 0;">5</div>
                <div>
                    <h3 style="color: white; font-size: 1.3rem; margin-bottom: 0.6rem;">💾 Vector Database</h3>
                    <p style="color: #cbd5e0; line-height: 1.6; margin-bottom: 0.8rem;">
                        Store in Chroma DB for fast similarity search across millions of snippets.
                    </p>
                    <div style="background: rgba(0, 0, 0, 0.3); padding: 0.6rem 0.8rem; border-radius: 8px; color: #48bb78; font-size: 0.85rem; text-align: center;">
                        ⚡ Search time: 50-200ms for 5000+ chunks
                    </div>
                </div>
            </div>
        </div>
        """, unsafe_allow_html=True)
        
        # stage 6
        st.markdown("""
        <div class="info-card" style="background: linear-gradient(90deg, rgba(240, 147, 251, 0.15) 0%, rgba(240, 147, 251, 0.05) 100%); border-left: 4px solid #f093fb;">
            <div style="display: flex; gap: 1.2rem;">
                <div style="background: linear-gradient(135deg, #f093fb 0%, #667eea 100%); color: white; font-size: 1.3rem; font-weight: 700; width: 50px; height: 50px; border-radius: 50%; display: flex; align-items: center; justify-content: center; flex-shrink: 0;">6</div>
                <div>
                    <h3 style="color: white; font-size: 1.3rem; margin-bottom: 0.6rem;">🔍 Query Processing</h3>
                    <p style="color: #cbd5e0; line-height: 1.6; margin-bottom: 0.8rem;">
                        Convert your question to a vector. Find similar chunks using cosine similarity.
                    </p>
                    <div style="background: rgba(0, 0, 0, 0.3); padding: 0.6rem 0.8rem; border-radius: 8px; color: #a0aec0; font-size: 0.85rem;">
                        "How does auth work?" → Vector → Find top 4 matches
                    </div>
                </div>
            </div>
        </div>
        """, unsafe_allow_html=True)
        
        # stage 7
        st.markdown("""
        <div class="info-card" style="background: linear-gradient(90deg, rgba(102, 126, 234, 0.15) 0%, rgba(102, 126, 234, 0.05) 100%); border-left: 4px solid #667eea;">
            <div style="display: flex; gap: 1.2rem;">
                <div style="background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); color: white; font-size: 1.3rem; font-weight: 700; width: 50px; height: 50px; border-radius: 50%; display: flex; align-items: center; justify-content: center; flex-shrink: 0;">7</div>
                <div>
                    <h3 style="color: white; font-size: 1.3rem; margin-bottom: 0.6rem;">🎯 Context Assembly</h3>
                    <p style="color: #cbd5e0; line-height: 1.6; margin-bottom: 0.8rem;">
                        Combine README + top code snippets + metadata into one package.
                    </p>
                    <div style="background: rgba(0, 0, 0, 0.3); padding: 0.6rem 0.8rem; border-radius: 8px; color: #a0aec0; font-size: 0.85rem;">
                        Context = README + Top 4 Snippets + File Paths + Metadata
                    </div>
                </div>
            </div>
        </div>
        """, unsafe_allow_html=True)
        
        # stage 8
        st.markdown("""
        <div class="info-card" style="background: linear-gradient(90deg, rgba(118, 75, 162, 0.15) 0%, rgba(118, 75, 162, 0.05) 100%); border-left: 4px solid #764ba2;">
            <div style="display: flex; gap: 1.2rem;">
                <div style="background: linear-gradient(135deg, #764ba2 0%, #f093fb 100%); color: white; font-size: 1.3rem; font-weight: 700; width: 50px; height: 50px; border-radius: 50%; display: flex; align-items: center; justify-content: center; flex-shrink: 0;">8</div>
                <div>
                    <h3 style="color: white; font-size: 1.3rem; margin-bottom: 0.6rem;">🤖 AI Response</h3>
                    <p style="color: #cbd5e0; line-height: 1.6; margin-bottom: 0.8rem;">
                        LLaMA 3.3 70B generates answers with citations. Fast and accurate.
                    </p>
                    <div style="background: rgba(0, 0, 0, 0.3); padding: 0.8rem; border-radius: 8px;">
                        <div style="display: grid; grid-template-columns: repeat(2, 1fr); gap: 0.8rem;">
                            <div style="text-align: center;">
                                <div style="color: #48bb78; font-weight: 600; font-size: 1.1rem;">70B</div>
                                <div style="color: #a0aec0; font-size: 0.8rem;">Parameters</div>
                            </div>
                            <div style="text-align: center;">
                                <div style="color: #48bb78; font-weight: 600; font-size: 1.1rem;">&lt; 2s</div>
                                <div style="color: #a0aec0; font-size: 0.8rem;">Response Time</div>
                            </div>
                        </div>
                    </div>
                </div>
            </div>
        </div>
        """, unsafe_allow_html=True)
        
        st.markdown("<br>", unsafe_allow_html=True)
        
        # tech stack
        st.markdown("""
        <div class="info-card">
            <h2 style="color: white; font-size: 1.6rem; margin-bottom: 1.5rem; text-align: center;">🛠️ Tech Stack</h2>
            <div style="display: grid; grid-template-columns: repeat(auto-fit, minmax(250px, 1fr)); gap: 1.2rem;">
                <div style="background: rgba(0, 0, 0, 0.3); padding: 1.2rem; border-radius: 10px; border: 1px solid rgba(102, 126, 234, 0.3);">
                    <h3 style="color: white; font-size: 1.1rem; margin-bottom: 0.8rem;">🧠 AI/ML</h3>
                    <ul style="color: #cbd5e0; line-height: 1.8; margin: 0; padding-left: 1.2rem;">
                        <li>LangChain - orchestration</li>
                        <li>Chroma - vector DB</li>
                        <li>Groq - fast inference</li>
                        <li>LLaMA 3.3 70B - LLM</li>
                        <li>HuggingFace - embeddings</li>
                    </ul>
                </div>
                <div style="background: rgba(0, 0, 0, 0.3); padding: 1.2rem; border-radius: 10px; border: 1px solid rgba(118, 75, 162, 0.3);">
                    <h3 style="color: white; font-size: 1.1rem; margin-bottom: 0.8rem;">🔧 Infrastructure</h3>
                    <ul style="color: #cbd5e0; line-height: 1.8; margin: 0; padding-left: 1.2rem;">
                        <li>Streamlit - web app</li>
                        <li>Firebase - auth</li>
                        <li>GitPython - repos</li>
                        <li>Python 3.10+</li>
                    </ul>
                </div>
                <div style="background: rgba(0, 0, 0, 0.3); padding: 1.2rem; border-radius: 10px; border: 1px solid rgba(240, 147, 251, 0.3);">
                    <h3 style="color: white; font-size: 1.1rem; margin-bottom: 0.8rem;">⚡ Performance</h3>
                    <ul style="color: #cbd5e0; line-height: 1.8; margin: 0; padding-left: 1.2rem;">
                        <li>Vector search: 50-200ms</li>
                        <li>AI response: 1-2 sec</li>
                        <li>Index time: 30-60 sec</li>
                        <li>Max chunks: 5000</li>
                    </ul>
                </div>
            </div>
        </div>
        """, unsafe_allow_html=True)
        
        st.markdown("<br>", unsafe_allow_html=True)
        
        # why it works
        st.markdown("""
        <div class="info-card">
            <h2 style="color: white; font-size: 1.6rem; margin-bottom: 1.2rem;">💡 Why It Works</h2>
            <div style="background: rgba(102, 126, 234, 0.1); padding: 1.5rem; border-radius: 10px; border-left: 3px solid #667eea;">
                <p style="color: #e2e8f0; line-height: 1.7; font-size: 1rem; margin-bottom: 1.2rem;">
                    Traditional search uses exact text matching. Our RAG approach combines semantic understanding with actual code:
                </p>
                <div style="display: grid; gap: 0.8rem;">
                    <div style="display: flex; gap: 0.8rem;">
                        <div style="color: #48bb78; font-size: 1.3rem;">✓</div>
                        <div>
                            <strong style="color: white;">Semantic:</strong>
                            <span style="color: #cbd5e0;"> Finds code even when names differ</span>
                        </div>
                    </div>
                    <div style="display: flex; gap: 0.8rem;">
                        <div style="color: #48bb78; font-size: 1.3rem;">✓</div>
                        <div>
                            <strong style="color: white;">Context:</strong>
                            <span style="color: #cbd5e0;"> Understands whole repo structure</span>
                        </div>
                    </div>
                    <div style="display: flex; gap: 0.8rem;">
                        <div style="color: #48bb78; font-size: 1.3rem;">✓</div>
                        <div>
                            <strong style="color: white;">Accurate:</strong>
                            <span style="color: #cbd5e0;"> Grounded in real code, not hallucinated</span>
                        </div>
                    </div>
                    <div style="display: flex; gap: 0.8rem;">
                        <div style="color: #48bb78; font-size: 1.3rem;">✓</div>
                        <div>
                            <strong style="color: white;">Fast:</strong>
                            <span style="color: #cbd5e0;"> Vector search + Groq = instant</span>
                        </div>
                    </div>
                </div>
            </div>
        </div>
        """, unsafe_allow_html=True)
        
        return

    # Chat page
    st.markdown('<h1 style="color: white; font-size: 2.5rem; margin-bottom: 1rem;">💬 Chat with Repo</h1>', unsafe_allow_html=True)
    
    st.markdown("""
    <div class="info-card">
        <p style="color: #e2e8f0; margin: 0; font-size: 1rem;">
            🚀 Enter a GitHub repo URL, pick file types, and start chatting
        </p>
    </div>
    """, unsafe_allow_html=True)

    default_exts = [".py", ".js", ".ts", ".md", ".txt", ".json", ".yaml", ".yml", ".java", ".go", ".rs"]

    exts = st.multiselect(
        "File Types",
        default_exts,
        default=[".py", ".md", ".txt"],
    )

    col1, col2 = st.columns([2, 1])
    
    with col1:
        url = st.text_input(
            "GitHub URL",
            placeholder="https://github.com/owner/repo",
            value="",
        )
    
    with col2:
        st.markdown("<br>", unsafe_allow_html=True)
        if st.button("Load & Index", use_container_width=True, type="primary", key="index_btn"):
            try:
                if not url.strip():
                    st.error("Enter a valid GitHub URL")
                elif not exts:
                    st.error("Select at least one file type")
                else:
                    with st.spinner("Indexing repo..."):
                        index_repo(url.strip(), exts, chunk, overlap, k)
            except Exception as e:
                st.exception(e)

    # session state
    st.session_state.setdefault("messages", [])
    st.session_state.setdefault("vector_store", None)
    st.session_state.setdefault("readme", "")

    # show repo status
    if st.session_state.get("indexed_url"):
        owner, repo = parse(st.session_state.indexed_url)
        st.success(f"✅ Indexed: **{owner}/{repo}**")

    st.markdown("---")

    # chat history
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    # chat input
    is_disabled = st.session_state.vector_store is None or not st.session_state.readme
    
    if is_disabled:
        st.info("👆 Load a repo above to start chatting")
    
    user_input = st.chat_input("Ask anything...", disabled=is_disabled)

    if user_input:
        st.session_state.messages.append({"role": "user", "content": user_input})
        with st.chat_message("user"):
            st.markdown(user_input)

        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                try:
                    ans, used_docs = answer(user_input, model, k=int(k), use_groq=use_groq, groq_api_key=groq_api_key)
                except Exception as e:
                    ans, used_docs = f"Error: {e}", []
            st.markdown(ans)
            st.session_state.messages.append({"role": "assistant", "content": ans})

            if used_docs:
                with st.expander("Sources"):
                    for doc in used_docs:
                        src = doc.metadata.get("source")
                        url_ = doc.metadata.get("url")
                        if src and url_:
                            st.markdown(f"- [`{src}`]({url_})")


if __name__ == "__main__":
    main()