# API Integration and Error Reference

This guide covers API authentication, error codes, rate limits and webhooks for developers integrating with the platform.

## 401 Unauthorized

A 401 response means the request was not authenticated.

1. Check that the request sends the header `Authorization: Bearer <api key>`.
2. Confirm the key belongs to the environment being called: sandbox keys start with `test_` and only work against the sandbox base URL; live keys start with `live_`.
3. Check whether the key was rotated or revoked under Developers > API keys. Revoked keys return 401 immediately.
4. OAuth access tokens expire after 60 minutes; request a new token with the refresh token.

## 403 Forbidden

The key is valid but lacks permission. Check the scopes assigned to the key under Developers > API keys > Scopes, and that the caller's IP address is on the allow list if IP restrictions are enabled.

## 429 Too Many Requests (rate limits)

The API allows 100 requests per minute per API key in live mode and 25 per minute in the sandbox.

1. Read the `Retry-After` response header; it gives the number of seconds to wait.
2. Implement exponential backoff with jitter, starting at 1 second and capped at 60 seconds.
3. Use the batch endpoints for bulk operations instead of many single requests.
4. A higher limit can be requested through the account manager for live keys.

## 500 and 503 server errors

1. Retry the request with the same `Idempotency-Key` header; retries with the same key within 24 hours never create duplicates.
2. If errors persist for more than 5 minutes, check the status page and open a ticket including the `X-Request-ID` response header value.

## Webhooks not received

1. Confirm the endpoint URL uses HTTPS and returns a 2xx status within 10 seconds.
2. Check delivery attempts under Developers > Webhooks > Deliveries. Failed deliveries are retried up to 8 times over 24 hours with exponential backoff.
3. Verify the webhook signature using the signing secret and the `X-Signature` header (HMAC-SHA256 of the raw request body). A signature mismatch is usually caused by parsing the body before verification.
4. An endpoint that fails for 3 consecutive days is disabled automatically and must be re-enabled manually.

## 400 and 422 validation errors

The response body contains an `errors` array naming each invalid field. Amounts must be integers in the smallest currency unit, dates must be ISO 8601, and JSON bodies must be sent with `Content-Type: application/json`.
