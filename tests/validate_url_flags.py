
import pandas as pd
import ipaddress
from urllib.parse import urlparse

# Load cleaned dataset
df = pd.read_csv("dataset/processed/cleaned_dataset.csv")

# Parse URLs
parsed_urls = df["url"].astype(str).apply(urlparse)


def is_ip_address(hostname):
    """Return 1 if hostname is a valid IPv4 or IPv6 address."""
    if not hostname:
        return 0

    try:
        ipaddress.ip_address(hostname)
        return 1
    except ValueError:
        return 0


# Calculate features
calculated_https = parsed_urls.apply(
    lambda parsed: int(parsed.scheme.lower() == "https")
)

calculated_ip = parsed_urls.apply(
    lambda parsed: is_ip_address(parsed.hostname)
)

# Compare with dataset
print("\n===== URL FLAG VALIDATION =====")

for feature, calculated in {
    "is_https": calculated_https,
    "is_ip": calculated_ip,
}.items():

    matches = (calculated == df[feature]).sum()
    mismatches = (calculated != df[feature]).sum()

    print(f"\nFeature: {feature}")
    print(f"Matches: {matches}/{len(df)}")
    print(f"Mismatches: {mismatches}")

    if mismatches:
        mask = calculated != df[feature]

        print("\nMismatch examples:")

        print(
            pd.DataFrame({
                "url": df.loc[mask, "url"],
                "dataset_value": df.loc[mask, feature],
                "calculated_value": calculated[mask],
            }).head(15).to_string(index=False)
        )

print("\n===== VALIDATION COMPLETED =====")
