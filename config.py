import os
from dotenv import load_dotenv
from delta_rest_client import DeltaRestClient

load_dotenv()

API_KEY    = os.getenv("hvp8oXzFg1u5D0ZIa6E6d0a1xyKtfB")
API_SECRET = os.getenv("1HQwQvBsXZOm0AorWikqqt7epeamBxMBCjdFw01E41xwpXpVVS5pG2eABmJ0")
PRODUCT_ID = int(os.getenv("PRODUCT_ID", 84))
USE_TESTNET = os.getenv("USE_TESTNET", "true").lower() == "true"

BASE_URL = (
    "https://cdn-ind.testnet.deltaex.org"
    if USE_TESTNET else
    "https://api.india.delta.exchange"
)

client = DeltaRestClient(
    base_url=BASE_URL,
    api_key=API_KEY,
    api_secret=API_SECRET
)