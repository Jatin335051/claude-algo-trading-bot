import os
from delta_rest_client import DeltaRestClient

# Paste your keys directly here for testing (remove after!)
API_KEY    = "hvp8oXzFg1u5D0ZIa6E6d0a1xyKtfB"
API_SECRET = "1HQwQvBsXZOm0AorWikqqt7epeamBxMBCjdFw01E41xwpXpVVS5pG2eABmJ0"

# India Testnet first
client = DeltaRestClient(
    base_url="https://cdn-ind.testnet.deltaex.org",
    api_key=API_KEY,
    api_secret=API_SECRET
)

# Test 1: Get wallet balance
print("=== Wallet Balance ===")
balance = client.get_wallet()
print(balance)

# Test 2: Find BTC perpetual product ID
print("\n=== BTC Perpetual Contracts ===")
products = client.get_products()
for p in products:
    if "BTC" in str(p.get("symbol", "")) and p.get("contract_type") == "perpetual_futures":
        print(f"  ID: {p['id']}  Symbol: {p['symbol']}")