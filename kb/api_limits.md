# API rate limits
API requests are limited to 100 requests per minute per API token.
If the limit is exceeded, the API returns HTTP 429.
Clients should use exponential backoff before retrying.
Rate limits may be lower in sandbox environments.
