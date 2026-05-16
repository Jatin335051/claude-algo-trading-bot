import os

from delta_rest_client import DeltaRestClient

try:
    from dotenv import load_dotenv
except ImportError:
    load_dotenv = None


if load_dotenv:
    load_dotenv()
elif os.path.exists(".env"):
    with open(".env", "r", encoding="utf-8") as env_file:
        for raw_line in env_file:
            line = raw_line.strip()
            if line and not line.startswith("#") and "=" in line:
                key, value = line.split("=", 1)
                os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))

client = DeltaRestClient(
    base_url=os.getenv("DELTA_BASE_URL", "https://cdn-ind.testnet.deltaex.org"),
    api_key=os.getenv("DELTA_KEY"),
    api_secret=os.getenv("DELTA_SECRET"),
)

products = client.get_products()
for product in products:
    symbol = str(product.get("symbol", ""))
    contract_type = str(product.get("contract_type", ""))
    if "BTC" in symbol and "perpetual" in contract_type:
        print(product.get("id"), symbol, contract_type)
