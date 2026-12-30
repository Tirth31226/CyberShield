
import ipaddress
from collections import Counter
from pathlib import Path
from urllib.parse import urlparse

import joblib
import numpy as np
import pandas as pd
import tldextract

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, ConfigDict, Field

from slowapi import Limiter, _rate_limit_exceeded_handler
from slowapi.util import get_remote_address
from slowapi.errors import RateLimitExceeded


# --------------------------------------------------
# 1. APPLICATION CONFIGURATION
# --------------------------------------------------

app = FastAPI(
    title="CyberShield API",
    description="Intelligent Phishing Detection System",
    version="2.0.0"
)


# --------------------------------------------------
# 2. RATE LIMITING CONFIGURATION
# --------------------------------------------------

limiter = Limiter(
    key_func=get_remote_address
)

app.state.limiter = limiter

app.add_exception_handler(
    RateLimitExceeded,
    _rate_limit_exceeded_handler
)


# --------------------------------------------------
# 3. CORS MIDDLEWARE CONFIGURATION
# --------------------------------------------------

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://127.0.0.1:5500",
        "http://localhost:5500"
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# --------------------------------------------------
# 4. HTTP SECURITY HEADERS
# --------------------------------------------------

@app.middleware("http")
async def add_security_headers(request: Request, call_next):

    response = await call_next(request)

    response.headers["X-Content-Type-Options"] = "nosniff"

    response.headers["X-Frame-Options"] = "DENY"

    response.headers["Referrer-Policy"] = (
        "strict-origin-when-cross-origin"
    )

    response.headers["Permissions-Policy"] = (
        "camera=(), microphone=(), geolocation=()"
    )

    response.headers["Cache-Control"] = "no-store"

    return response


# --------------------------------------------------
# 5. LOAD TRAINED V2 MACHINE LEARNING MODEL
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent

MODEL_PATH = (
    BASE_DIR
    / "ml"
    / "phishing_model_v2_candidate.pkl"
)

try:

    artifact = joblib.load(MODEL_PATH)

    model = artifact["model"]

    feature_columns = artifact["feature_columns"]

    threshold = artifact["threshold"]

    # Validate V2 model version
    if artifact.get("version") != "2.0-candidate":
        raise ValueError(
            "Invalid CyberShield V2 model version."
        )

    # Validate feature count
    if len(feature_columns) != 24:
        raise ValueError(
            "Expected exactly 24 V2 model features."
        )

    # Validate unique feature names
    if len(set(feature_columns)) != 24:
        raise ValueError(
            "Duplicate feature names found in V2 model."
        )

    # Validate V2 experimental features
    expected_new_features = [
        "subdomain_length",
        "subdomain_entropy"
    ]

    if feature_columns[-2:] != expected_new_features:
        raise ValueError(
            "V2 experimental feature configuration mismatch."
        )

    # Validate estimator
    if not hasattr(model, "predict_proba"):
        raise ValueError(
            "V2 model does not support probability prediction."
        )

    # Validate classification threshold
    if not 0 <= threshold <= 1:
        raise ValueError(
            "Invalid V2 classification threshold."
        )

    print("\n" + "=" * 55)
    print("CYBERSHIELD V2 MODEL LOADED SUCCESSFULLY")
    print("=" * 55)

    print(f"Model       : {artifact['model_name']}")
    print(f"Version     : {artifact['version']}")
    print(f"Features    : {len(feature_columns)}")
    print(f"Threshold   : {threshold}")
    print(f"Estimator   : {type(model).__name__}")

    print("=" * 55 + "\n")

except Exception as error:

    raise RuntimeError(
        f"Failed to load CyberShield V2 model: {error}"
    ) from error


# --------------------------------------------------
# 6. TLD EXTRACTOR CONFIGURATION
# --------------------------------------------------

extractor = tldextract.TLDExtract(
    include_psl_private_domains=False
)


# --------------------------------------------------
# 7. REQUEST VALIDATION MODEL
# --------------------------------------------------

class URLRequest(BaseModel):

    model_config = ConfigDict(
        extra="forbid",
        str_strip_whitespace=False
    )

    url: str = Field(
        ...,
        min_length=1,
        max_length=10000,
        description="URL to check for phishing"
    )


# --------------------------------------------------
# 8. IP ADDRESS DETECTION
# --------------------------------------------------

def is_ip_address(hostname):

    if not hostname:
        return 0

    try:

        ipaddress.ip_address(hostname)

        return 1

    except ValueError:

        return 0


# --------------------------------------------------
# 9. SHANNON ENTROPY CALCULATION
# --------------------------------------------------

def calculate_entropy(value):

    counts = Counter(value)

    length = len(value)

    if length == 0:
        return 0.0

    entropy = -sum(
        (count / length) * np.log2(count / length)
        for count in counts.values()
    )

    return float(entropy)


# --------------------------------------------------
# 10. URL FEATURE EXTRACTION - V2
# --------------------------------------------------

def extract_url_features(url):

    parsed = urlparse(url)

    hostname = parsed.hostname

    if not hostname:
        raise ValueError("Invalid URL hostname.")

    extracted = extractor(url)

    # ----------------------------------------------
    # DOMAIN CALCULATION
    # ----------------------------------------------

    dom = (
        extracted.domain + "." + extracted.suffix
        if extracted.domain and extracted.suffix
        else extracted.domain or extracted.suffix
    )

    tld = extracted.suffix

    # ----------------------------------------------
    # V2 EXPERIMENTAL FEATURES
    # ----------------------------------------------

    subdomain = (
        extracted.subdomain or ""
    ).lower()

    subdomain_length = len(subdomain)

    subdomain_entropy = calculate_entropy(
        subdomain
    )

    # ----------------------------------------------
    # BASIC URL FEATURES
    # ----------------------------------------------

    url_len = len(url)

    dom_len = len(dom)

    is_ip = is_ip_address(hostname)

    tld_len = len(tld)

    subdom_cnt = (
        len(extracted.subdomain.split("."))
        if extracted.subdomain
        else 0
    )

    # ----------------------------------------------
    # CHARACTER COUNTS
    # ----------------------------------------------

    letter_cnt = sum(
        c.isalpha() for c in url
    )

    digit_cnt = sum(
        c.isdigit() for c in url
    )

    special_cnt = (
        url_len - letter_cnt - digit_cnt
    )

    eq_cnt = url.count("=")

    qm_cnt = url.count("?")

    amp_cnt = url.count("&")

    dot_cnt = url.count(".")

    dash_cnt = url.count("-")

    under_cnt = url.count("_")

    # ----------------------------------------------
    # CHARACTER RATIOS
    # ----------------------------------------------

    letter_ratio = letter_cnt / url_len

    digit_ratio = digit_cnt / url_len

    spec_ratio = special_cnt / url_len

    # ----------------------------------------------
    # HTTPS DETECTION
    # ----------------------------------------------

    is_https = int(
        parsed.scheme.lower() == "https"
    )

    # ----------------------------------------------
    # SLASH COUNT
    # ----------------------------------------------

    slash_cnt = url.count("/")

    # ----------------------------------------------
    # URL ENTROPY
    # ----------------------------------------------

    entropy = calculate_entropy(url)

    # ----------------------------------------------
    # PATH AND QUERY LENGTHS
    # ----------------------------------------------

    path_len = len(parsed.path)

    query_len = len(parsed.query)

    # ----------------------------------------------
    # COMPLETE 24-FEATURE DICTIONARY
    # ----------------------------------------------

    features = {

        # Original 22 features

        "url_len": url_len,
        "dom_len": dom_len,
        "is_ip": is_ip,
        "tld_len": tld_len,
        "subdom_cnt": subdom_cnt,
        "letter_cnt": letter_cnt,
        "digit_cnt": digit_cnt,
        "special_cnt": special_cnt,
        "eq_cnt": eq_cnt,
        "qm_cnt": qm_cnt,
        "amp_cnt": amp_cnt,
        "dot_cnt": dot_cnt,
        "dash_cnt": dash_cnt,
        "under_cnt": under_cnt,
        "letter_ratio": letter_ratio,
        "digit_ratio": digit_ratio,
        "spec_ratio": spec_ratio,
        "is_https": is_https,
        "slash_cnt": slash_cnt,
        "entropy": entropy,
        "path_len": path_len,
        "query_len": query_len,

        # New V2 features

        "subdomain_length": subdomain_length,
        "subdomain_entropy": subdomain_entropy
    }

    return features


# --------------------------------------------------
# 11. ROOT ENDPOINT
# --------------------------------------------------

@app.get("/")
def root():

    return {
        "message": "Welcome to CyberShield API",
        "status": "running",
        "version": "2.0.0",
        "model": artifact["model_name"],
        "model_version": artifact["version"],
        "feature_count": len(feature_columns)
    }


# --------------------------------------------------
# 12. HEALTH CHECK ENDPOINT
# --------------------------------------------------

@app.get("/health")
def health_check():

    return {
        "status": "healthy",
        "model_loaded": model is not None,
        "model_name": artifact["model_name"],
        "model_version": artifact["version"],
        "feature_count": len(feature_columns),
        "threshold": threshold
    }


# --------------------------------------------------
# 13. PHISHING PREDICTION ENDPOINT
# --------------------------------------------------

@app.post("/predict")
@limiter.limit("30/minute")
def predict_url(
    request: Request,
    url_request: URLRequest
):

    url = url_request.url

    # ----------------------------------------------
    # REJECT WHITESPACE AND CONTROL CHARACTERS
    # ----------------------------------------------

    if any(
        char.isspace()
        or ord(char) < 32
        or ord(char) == 127
        for char in url
    ):

        raise HTTPException(
            status_code=400,
            detail=(
                "URL must not contain whitespace "
                "or control characters."
            )
        )

    url = url.strip()

    # ----------------------------------------------
    # URL FORMAT VALIDATION
    # ----------------------------------------------

    try:

        if not url:

            raise ValueError(
                "URL cannot be empty."
            )

        parsed = urlparse(url)

        if (
            parsed.scheme.lower() not in ("http", "https")
            or not parsed.netloc
            or not parsed.hostname
        ):

            raise ValueError(
                "Please provide a valid HTTP or HTTPS URL."
            )

        # Validate hostname and port parsing
        _ = parsed.port

    except ValueError as error:

        raise HTTPException(
            status_code=400,
            detail=str(error)
        )

    # ----------------------------------------------
    # FEATURE EXTRACTION AND V2 PREDICTION
    # ----------------------------------------------

    try:

        # Extract all 24 features
        features = extract_url_features(url)

        # Validate all required model features
        missing_features = [
            column
            for column in feature_columns
            if column not in features
        ]

        if missing_features:

            raise ValueError(
                "Missing required model features."
            )

        # Create DataFrame in exact V2 model order
        input_data = pd.DataFrame(
            [
                [
                    features[column]
                    for column in feature_columns
                ]
            ],
            columns=feature_columns
        )

        # Generate probability predictions
        probabilities = model.predict_proba(
            input_data
        )[0]

        # Locate phishing class probability
        classes = list(model.classes_)

        if 1 not in classes:

            raise ValueError(
                "Phishing class not found in model."
            )

        phishing_index = classes.index(1)

        phishing_probability = float(
            probabilities[phishing_index]
        )

        # Apply V2 classification threshold
        prediction = int(
            phishing_probability >= threshold
        )

        if prediction == 1:

            result = "Phishing"

            confidence = phishing_probability

        else:

            result = "Legitimate"

            confidence = 1.0 - phishing_probability

        # ------------------------------------------
        # API RESPONSE
        # ------------------------------------------

        return {

            "success": True,

            "url": url,

            "prediction": result,

            "label": prediction,

            "phishing_probability": round(
                phishing_probability,
                6
            ),

            "confidence": round(
                confidence,
                6
            ),

            "threshold": threshold,

            "model": artifact["model_name"],

            "model_version": artifact["version"],

            "feature_count": len(feature_columns)
        }

    except HTTPException:

        raise

    except Exception:

        raise HTTPException(
            status_code=500,
            detail="An error occurred during URL analysis."
        )
