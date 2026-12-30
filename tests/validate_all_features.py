
import pandas as pd
import numpy as np
import ipaddress
import tldextract

from collections import Counter
from urllib.parse import urlparse


# ==========================================
# 1. LOAD DATASET
# ==========================================

print("\nLoading cleaned dataset...")

df = pd.read_csv("dataset/processed/cleaned_dataset.csv")

print("Dataset loaded:", len(df), "records")


# ==========================================
# 2. INITIALIZE URL PARSERS
# ==========================================

extractor = tldextract.TLDExtract(
    include_psl_private_domains=False
)

urls = df["url"].astype(str)

parsed_urls = urls.apply(urlparse)


# ==========================================
# 3. DOMAIN FEATURES
# ==========================================

print("\nCalculating domain features...")

domain_results = urls.apply(extractor)

dom = domain_results.apply(
    lambda x: (
        x.domain + "." + x.suffix
        if x.domain and x.suffix
        else x.domain or x.suffix
    )
)

tld = domain_results.apply(lambda x: x.suffix)

subdom_cnt = domain_results.apply(
    lambda x: len(x.subdomain.split("."))
    if x.subdomain else 0
)

dom_len = dom.str.len().fillna(0)

tld_len = tld.str.len().fillna(0)


# ==========================================
# 4. CHARACTER FEATURES
# ==========================================

print("Calculating character features...")

url_len = urls.str.len()

letter_cnt = urls.apply(
    lambda s: sum(c.isalpha() for c in s)
)

digit_cnt = urls.apply(
    lambda s: sum(c.isdigit() for c in s)
)

special_cnt = url_len - letter_cnt - digit_cnt

eq_cnt = urls.str.count("=")
qm_cnt = urls.str.count(r"\?")
amp_cnt = urls.str.count("&")
dot_cnt = urls.str.count(r"\.")
dash_cnt = urls.str.count("-")
under_cnt = urls.str.count("_")
slash_cnt = urls.str.count("/")


# ==========================================
# 5. CHARACTER RATIOS
# ==========================================

print("Calculating character ratios...")

letter_ratio = letter_cnt / url_len
digit_ratio = digit_cnt / url_len
spec_ratio = special_cnt / url_len


# ==========================================
# 6. HTTPS AND IP FEATURES
# ==========================================

print("Calculating URL flags...")


def is_ip_address(hostname):

    if not hostname:
        return 0

    try:
        ipaddress.ip_address(hostname)
        return 1

    except ValueError:
        return 0


is_ip = parsed_urls.apply(
    lambda x: is_ip_address(x.hostname)
)

is_https = parsed_urls.apply(
    lambda x: int(x.scheme.lower() == "https")
)


# ==========================================
# 7. ENTROPY
# ==========================================

print("Calculating Shannon entropy...")


def calculate_entropy(value):

    counts = Counter(value)
    length = len(value)

    return -sum(
        (count / length) * np.log2(count / length)
        for count in counts.values()
    )


entropy = urls.apply(calculate_entropy)


# ==========================================
# 8. PATH AND QUERY FEATURES
# ==========================================

print("Calculating path and query lengths...")

path_len = parsed_urls.apply(
    lambda x: len(x.path)
)

query_len = parsed_urls.apply(
    lambda x: len(x.query)
)


# ==========================================
# 9. COLLECT ALL FEATURES
# ==========================================

calculated = pd.DataFrame({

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
    "query_len": query_len

})


# ==========================================
# 10. VALIDATE ALL 22 FEATURES
# ==========================================

print("\n" + "=" * 60)
print("CYBERSHIELD - COMPREHENSIVE FEATURE VALIDATION")
print("=" * 60)

total_passed = 0
total_failed = 0

for feature in calculated.columns:

    expected = df[feature]
    actual = calculated[feature]

    if feature in [
        "letter_ratio",
        "digit_ratio",
        "spec_ratio",
        "entropy"
    ]:

        matches = np.isclose(
            actual,
            expected,
            rtol=0,
            atol=1e-8
        )

    else:

        matches = actual == expected

    passed = int(matches.sum())
    failed = int((~matches).sum())

    total_passed += passed
    total_failed += failed

    status = "PASS" if failed == 0 else "FAIL"

    print(
        f"{feature:15} | "
        f"{status:4} | "
        f"{passed}/{len(df)} | "
        f"Mismatches: {failed}"
    )

    if failed > 0:

        mismatch_indices = np.where(~matches)[0][:5]

        print("  Sample mismatches:")

        for index in mismatch_indices:

            print(
                f"  URL: {urls.iloc[index]}"
            )

            print(
                f"  Expected: {expected.iloc[index]}"
            )

            print(
                f"  Actual: {actual.iloc[index]}"
            )


# ==========================================
# 11. FINAL SUMMARY
# ==========================================

print("\n" + "=" * 60)
print("FINAL VALIDATION SUMMARY")
print("=" * 60)

print("Total features:", len(calculated.columns))
print("Total comparisons:", total_passed + total_failed)
print("Successful comparisons:", total_passed)
print("Failed comparisons:", total_failed)

if total_failed == 0:

    print("\nALL 22 FEATURES VALIDATED SUCCESSFULLY!")

else:

    print("\nVALIDATION FAILED - INVESTIGATION REQUIRED.")

print("=" * 60)
